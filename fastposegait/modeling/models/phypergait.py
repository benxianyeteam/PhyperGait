import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F

from ..base_model import BaseModel
from ..graph import Graph
from ..components import (
    SeparateBNNecks,
    SeparateFCs,
    PackSequenceWrapper,
    SemanticPyramidPooling,
    UnitConv2D,
)


class CoPHBlock(nn.Module):
    """
    Collaborative Physical--Hypergraph (CoPH) block.

    The physical-graph and Part-Aware Adaptive Hypergraph Convolution
    (PA-AHC) branches use independent feature transformations and
    topology-specific propagation. Their outputs are concatenated and
    projected only after branch-specific message passing.
    """

    def __init__(self, in_channels, out_channels, physical_adjacency,
                 num_heads=8, top_k=5,
                 stem_dim=None, joint_format='coco',
                 use_stem=True,
                 bn_init=0.5,
                 use_part_prior=True,
                 part_prior_scale=0.5,
                 use_relation_importance=True,
                 distance_metric='gated'):
        super().__init__()

        self.use_relation_importance = use_relation_importance
        self.out_channels = out_channels
        self.top_k = top_k
        self.use_part_prior = use_part_prior
        self.distance_metric = distance_metric

        # ------------------------------------------------------------
        # Stem projection
        # ------------------------------------------------------------
        if use_stem:
            if stem_dim is None:
                stem_dim = max(num_heads * 4, 64)
            stem_dim = (stem_dim // num_heads) * num_heads
            assert stem_dim % num_heads == 0 and stem_dim >= num_heads

            self.embedding_stem = nn.Sequential(
                nn.Conv2d(in_channels, stem_dim, kernel_size=1),
                nn.BatchNorm2d(stem_dim),
                nn.ReLU(inplace=True),
            )
            embedding_dim = stem_dim
        else:
            self.embedding_stem = nn.Identity()
            embedding_dim = in_channels

        self.embedding_dim = embedding_dim

        # ------------------------------------------------------------
        # Effective heads
        # ------------------------------------------------------------
        effective_heads = num_heads
        while (
            embedding_dim % effective_heads != 0
            or out_channels % effective_heads != 0
        ) and effective_heads > 1:
            effective_heads //= 2

        self.num_heads = effective_heads
        self.channels_per_head = out_channels // effective_heads
        descriptor_dim = max((embedding_dim // effective_heads) // 2, 4)
        self.descriptor_dim = descriptor_dim

        # Learnable gamma in the gated cosine/Euclidean metric.
        if distance_metric == 'gated':
            self.metric_gate_logit = nn.Parameter(torch.zeros(1))

        # ------------------------------------------------------------
        # Hypergraph construction projection
        # ------------------------------------------------------------
        self.joint_embedding_projection = nn.Conv1d(
            embedding_dim,
            effective_heads * descriptor_dim,
            kernel_size=1,
        )
        self.hyperedge_coefficient_projection = nn.Sequential(
            nn.Conv1d(
                embedding_dim,
                effective_heads * descriptor_dim,
                kernel_size=1,
            ),
            nn.LeakyReLU(),
            nn.Conv1d(
                effective_heads * descriptor_dim,
                effective_heads,
                kernel_size=1,
            ),
            nn.Tanh(),
        )

        # ------------------------------------------------------------
        # Physical adjacency
        # ------------------------------------------------------------
        if physical_adjacency.ndim == 3:
            base_adjacency = physical_adjacency.sum(0)
        else:
            base_adjacency = physical_adjacency
        self.register_buffer(
            'physical_adjacency_base',
            base_adjacency.float(),
            persistent=False,
        )
        num_joints = base_adjacency.shape[-1]
        self.num_joints = num_joints

        # ------------------------------------------------------------
        # M_rel in the paper.
        # ------------------------------------------------------------
        if self.use_relation_importance:
            self.relation_importance_logits = nn.Parameter(
                torch.zeros(effective_heads, num_joints, num_joints)
            )

        # ------------------------------------------------------------
        # M_edge in the paper.
        # ------------------------------------------------------------
        self.physical_edge_importance = nn.Parameter(
            torch.ones(effective_heads, num_joints, num_joints)
        )

        part_aware_prior = self._build_part_aware_prior(
            num_joints=num_joints,
            num_heads=effective_heads,
            joint_format=joint_format,
        )
        self.register_buffer(
            'part_aware_prior',
            part_aware_prior,
            persistent=False,
        )
        if use_part_prior:
            self.part_prior_strength = nn.Parameter(
                torch.ones(1) * float(part_prior_scale)
            )

        # ------------------------------------------------------------
        # Separate feature transforms: physical & hypergraph branches
        # ------------------------------------------------------------
        self.physical_transform = nn.Conv2d(
            embedding_dim, out_channels, kernel_size=1
        )
        self.hypergraph_transform = nn.Conv2d(
            embedding_dim, out_channels, kernel_size=1
        )

        self.fusion_projection = nn.Sequential(
            nn.Conv2d(out_channels * 2, out_channels, kernel_size=1),
        )
        self.fusion_bn = nn.BatchNorm2d(out_channels)

        if in_channels == out_channels:
            self.residual_mapping = lambda x: x
        else:
            self.residual_mapping = nn.Sequential(
                nn.Conv2d(in_channels, out_channels, kernel_size=1),
                nn.BatchNorm2d(out_channels),
            )

        self.activation = nn.ReLU(inplace=True)
        self.incidence_softmax = nn.Softmax(dim=-1)

        self._init_weights(bn_init=bn_init)

    def _init_weights(self, bn_init=0.5):
        for m in self.modules():
            if isinstance(m, (nn.Conv2d, nn.Conv1d)):
                if m.weight is not None:
                    nn.init.kaiming_normal_(m.weight, mode='fan_out')
                if m.bias is not None:
                    nn.init.constant_(m.bias, 0)
            elif isinstance(m, nn.BatchNorm2d):
                nn.init.constant_(m.weight, 1.0)
                nn.init.constant_(m.bias, 0.0)
        nn.init.constant_(self.fusion_bn.weight, bn_init)

    @staticmethod
    def _hypergraph_normalize(incidence_matrix, hyperedge_coefficients):
        coefficient_matrix = torch.diag_embed(hyperedge_coefficients)
        hyperedge_degree = (
            torch.norm(incidence_matrix, p=1, dim=2, keepdim=True) + 1e-8
        )
        normalized_coefficients = coefficient_matrix / hyperedge_degree
        weighted_incidence = incidence_matrix @ coefficient_matrix
        joint_degree = (
            torch.norm(weighted_incidence, p=1, dim=3, keepdim=True) + 1e-8
        )
        normalized_incidence = weighted_incidence / joint_degree
        return (
            normalized_incidence
            @ normalized_coefficients
            @ incidence_matrix.transpose(-1, -2)
        )

    @staticmethod
    def _row_normalize(operator):
        row_degree = operator.abs().sum(dim=-1, keepdim=True).clamp(min=1e-8)
        return operator / row_degree

    def _build_physical_adjacency(self, device, dtype):
        """Construct A_phys = A_base * M_edge for each head."""
        base_adjacency = self.physical_adjacency_base.to(
            device=device, dtype=dtype
        )
        num_joints = base_adjacency.shape[-1]
        physical_adjacency = (
            base_adjacency.unsqueeze(0)
            .expand(self.num_heads, num_joints, num_joints)
            .clone()
        )
        edge_importance = self.physical_edge_importance.to(
            device=device, dtype=dtype
        )
        edge_importance = edge_importance[:, :num_joints, :num_joints]
        return physical_adjacency * edge_importance

    @staticmethod
    def _build_part_aware_prior(num_joints, num_heads, joint_format='coco'):
        prior = torch.zeros(num_joints, num_joints, dtype=torch.float32)
        jf = joint_format.lower()

        if jf in ['coco', 'coco17', 'coco_17']:
            parts = [
                [5, 7, 9], [6, 8, 10], [11, 13, 15], [12, 14, 16],
                [0, 1, 2, 3, 4], [5, 6, 11, 12],
                [11, 12, 13, 14, 15, 16], [5, 6, 7, 8, 9, 10],
            ]
            prior[:num_joints, :num_joints] = 1.0
            for part in parts:
                for i in part:
                    for j in part:
                        if i < num_joints and j < num_joints:
                            prior[i, j] = 0.0
            gait_pairs = [
                (5, 6), (7, 8), (9, 10), (11, 12), (13, 14), (15, 16),
                (5, 12), (6, 11), (9, 12), (10, 11),
                (7, 14), (8, 13), (9, 16), (10, 15),
            ]
            for i, j in gait_pairs:
                if i < num_joints and j < num_joints:
                    prior[i, j] = 0.2
                    prior[j, i] = 0.2
            lower = [11, 12, 13, 14, 15, 16]
            for i in lower:
                for j in lower:
                    if i < num_joints and j < num_joints:
                        prior[i, j] = 0.0

        elif jf in ['coco-no-head', 'coco_no_head']:
            parts = [
                [0, 2, 4], [1, 3, 5], [6, 8, 10], [7, 9, 11],
                [0, 2, 4, 1, 3, 5], [6, 8, 10, 7, 9, 11],
            ]
            prior[:num_joints, :num_joints] = 1.0
            for part in parts:
                for i in part:
                    for j in part:
                        if i < num_joints and j < num_joints:
                            prior[i, j] = 0.0
            gait_pairs = [
                (0, 1), (2, 3), (4, 5), (6, 7), (8, 9), (10, 11),
                (0, 7), (1, 6), (4, 7), (5, 6),
            ]
            for i, j in gait_pairs:
                if i < num_joints and j < num_joints:
                    prior[i, j] = 0.2
                    prior[j, i] = 0.2
        else:
            prior[:num_joints, :num_joints] = 0.0

        for i in range(num_joints):
            prior[i, i] = 0.0

        prior = prior.view(1, 1, num_joints, num_joints)
        prior = prior.repeat(1, num_heads, 1, 1)
        return prior

    def _compute_inter_joint_distance(self, joint_embeddings):
        """Compute the paper's cosine, Euclidean, or gated distance."""
        if self.distance_metric == 'cosine':
            normalized_embeddings = F.normalize(
                joint_embeddings, p=2, dim=-1
            )
            return 1.0 - torch.matmul(
                normalized_embeddings,
                normalized_embeddings.transpose(-1, -2),
            )
        if self.distance_metric == 'gated':
            normalized_embeddings = F.normalize(
                joint_embeddings, p=2, dim=-1
            )
            cosine_distance = 1.0 - torch.matmul(
                normalized_embeddings,
                normalized_embeddings.transpose(-1, -2),
            )
            euclidean_distance = torch.cdist(
                joint_embeddings, joint_embeddings, p=2
            )
            euclidean_distance = euclidean_distance / (
                euclidean_distance.mean(
                    dim=(-1, -2), keepdim=True
                ) + 1e-6
            )
            metric_gate = torch.sigmoid(self.metric_gate_logit)
            return (
                metric_gate * cosine_distance
                + (1.0 - metric_gate) * euclidean_distance
            )
        if self.distance_metric == 'euclidean':
            return torch.cdist(joint_embeddings, joint_embeddings, p=2)
        raise ValueError(
            f"Unsupported inter-joint distance metric: {self.distance_metric}"
        )

    def forward(self, input_features):
        """Apply CoPH to input features shaped [N, C, T, V]."""
        batch_size, _, frames, num_joints = input_features.size()
        num_heads = self.num_heads

        # Z and temporally aggregated descriptors in the paper.
        embedded_features = self.embedding_stem(input_features)
        sequence_descriptors = embedded_features.mean(dim=2)
        joint_embeddings = self.joint_embedding_projection(
            sequence_descriptors
        )
        joint_embeddings = (
            joint_embeddings
            .view(
                batch_size,
                num_heads,
                self.descriptor_dim,
                num_joints,
            )
            .permute(0, 1, 3, 2)
            .contiguous()
        )

        adjusted_distance = self._compute_inter_joint_distance(
            joint_embeddings
        )

        # D_tilde = D + lambda_p P.
        if self.use_part_prior:
            part_aware_prior = self.part_aware_prior.to(
                device=adjusted_distance.device,
                dtype=adjusted_distance.dtype,
            )
            part_aware_prior = part_aware_prior[
                :, :, :adjusted_distance.size(-2), :adjusted_distance.size(-1)
            ]
            prior_strength = F.relu(self.part_prior_strength)
            adjusted_distance = (
                adjusted_distance + prior_strength * part_aware_prior
            )

        # H: part-aware adaptive incidence matrix.
        effective_k = min(self.top_k, adjusted_distance.size(-1))
        topk_distances, topk_indices = torch.topk(
            adjusted_distance,
            effective_k,
            dim=-1,
            largest=False,
        )
        topk_memberships = self.incidence_softmax(-topk_distances)
        incidence_matrix = torch.zeros_like(adjusted_distance)
        incidence_matrix = torch.scatter(
            incidence_matrix,
            dim=-1,
            index=topk_indices,
            src=topk_memberships,
        )

        # w_e and G_0 in the paper.
        hyperedge_coefficients = self.hyperedge_coefficient_projection(
            sequence_descriptors
        )
        hypergraph_operator = self._hypergraph_normalize(
            incidence_matrix,
            hyperedge_coefficients,
        )

        # G_hyper = RowNorm(G_0 * M_rel).
        if self.use_relation_importance:
            relation_importance = (
                torch.sigmoid(self.relation_importance_logits) * 2.0
            )
            relation_importance = relation_importance.to(
                device=hypergraph_operator.device,
                dtype=hypergraph_operator.dtype,
            )
            relation_importance = relation_importance[
                :,
                :hypergraph_operator.size(-2),
                :hypergraph_operator.size(-1),
            ]
            hypergraph_operator = (
                hypergraph_operator * relation_importance.unsqueeze(0)
            )

        if not self.training:
            self.last_hypergraph_operator = (
                hypergraph_operator.detach().mean(dim=1).float().cpu()
            )
        hypergraph_operator = self._row_normalize(hypergraph_operator)

        # A_phys = RowNorm(A_base * M_edge).
        physical_adjacency = self._build_physical_adjacency(
            device=input_features.device,
            dtype=hypergraph_operator.dtype,
        )
        physical_adjacency = self._row_normalize(physical_adjacency)

        # Independent T_p and T_h feature transformations.
        physical_features = self.physical_transform(embedded_features)
        hypergraph_features = self.hypergraph_transform(embedded_features)
        physical_features = physical_features.view(
            batch_size,
            num_heads,
            self.channels_per_head,
            frames,
            num_joints,
        )
        hypergraph_features = hypergraph_features.view(
            batch_size,
            num_heads,
            self.channels_per_head,
            frames,
            num_joints,
        )

        # Topology-specific propagation before collaboration.
        physical_output = torch.einsum(
            'kuv,nkctv->nkctu',
            physical_adjacency,
            physical_features,
        ).contiguous()
        hypergraph_output = torch.einsum(
            'nkuv,nkctv->nkctu',
            hypergraph_operator,
            hypergraph_features,
        ).contiguous()

        merged_features = torch.cat(
            [physical_output, hypergraph_output], dim=2
        )
        merged_features = merged_features.view(
            batch_size,
            self.out_channels * 2,
            frames,
            num_joints,
        )
        fused_features = self.fusion_projection(merged_features)
        output_features = (
            self.fusion_bn(fused_features)
            + self.residual_mapping(input_features)
        )
        return self.activation(output_features)


class CoPHTCNStage(nn.Module):
    """A PhyperGait stage composed of a CoPH block and temporal convolution."""

    def __init__(self, in_channels, out_channels, physical_adjacency,
                 num_heads=1, top_k=5,
                 joint_format='coco',
                 use_stem=True,
                 bn_init=0.5,
                 use_part_prior=True,
                 part_prior_scale=0.5,
                 use_relation_importance=True,
                 distance_metric='gated'):
        super().__init__()
        coph_channels = out_channels // 2
        coph_skip_channels = out_channels - coph_channels
        temporal_channels = out_channels // 3 + 1
        temporal_skip_channels = out_channels // 3
        input_projection_channels = (
            out_channels - temporal_skip_channels - temporal_channels
        )
        self.coph = CoPHBlock(
            in_channels=in_channels,
            out_channels=coph_channels,
            physical_adjacency=physical_adjacency,
            num_heads=num_heads,
            top_k=top_k,
            joint_format=joint_format,
            use_stem=use_stem,
            bn_init=bn_init,
            use_part_prior=use_part_prior,
            part_prior_scale=part_prior_scale,
            use_relation_importance=use_relation_importance,
            distance_metric=distance_metric,
        )

        self.temporal_conv = UnitConv2D(
            D_in=out_channels,
            D_out=temporal_channels,
            kernel_size=9,
        )

        self.coph_skip = nn.Sequential(
            nn.Conv2d(in_channels, coph_skip_channels, kernel_size=1),
            nn.BatchNorm2d(coph_skip_channels),
        )

        self.temporal_skip = nn.Sequential(
            nn.Conv2d(out_channels, temporal_skip_channels, kernel_size=1),
            nn.BatchNorm2d(temporal_skip_channels),
        )

        self.input_projection = UnitConv2D(
            D_in=in_channels,
            D_out=input_projection_channels,
            kernel_size=1,
            dropout=0
        )

    def forward(self, input_features):
        spatial_features = torch.cat(
            [
                self.coph(input_features),
                self.coph_skip(input_features),
            ],
            dim=1,
        )
        return torch.cat(
            [
                self.temporal_conv(spatial_features),
                self.temporal_skip(spatial_features),
                self.input_projection(input_features),
            ],
            dim=1
        )



class PhyperGaitStream(nn.Module):
    """One of the independent joint, bone, or velocity streams."""

    def __init__(self, channel_schedule, input_channels,
                 joint_format='coco', num_heads=1,
                 top_k=5,
                 use_part_prior=True,
                 part_prior_scale=0.5,
                 use_relation_importance=True,
                 distance_metric='gated',
                 ):
        super().__init__()

        self.joint_format = joint_format

        self.graph = Graph(joint_format)
        physical_adjacency = torch.from_numpy(
            self.graph.A.astype(np.float32)
        )

        num_joints = physical_adjacency.shape[-1]
        self.data_bn = nn.BatchNorm1d(input_channels * num_joints)

        stemmed_stage_count = 3
        stages = []
        for stage_idx in range(len(channel_schedule) - 1):
            stages.append(CoPHTCNStage(
                in_channels=(
                    input_channels
                    if stage_idx == 0
                    else channel_schedule[stage_idx]
                ),
                out_channels=channel_schedule[stage_idx + 1],
                physical_adjacency=physical_adjacency,
                joint_format=joint_format,
                num_heads=num_heads,
                top_k=top_k,
                use_stem=stage_idx < stemmed_stage_count,
                bn_init=0.5 if stage_idx < stemmed_stage_count else 1e-6,
                use_part_prior=use_part_prior,
                part_prior_scale=part_prior_scale,
                use_relation_importance=use_relation_importance,
                distance_metric=distance_metric,
            ))

        self.stages = nn.ModuleList(stages)
        self.temporal_pooling = PackSequenceWrapper(torch.mean)
        self.semantic_pyramid_pooling = SemanticPyramidPooling(
            joint_format=self.joint_format
        )

    def forward(self, stream_input, sequence_lengths):
        batch_size, channels, frames, num_joints, persons = (
            stream_input.size()
        )

        features = (
            stream_input
            .permute(0, 4, 3, 1, 2)
            .contiguous()
            .view(batch_size, persons * num_joints * channels, frames)
        )
        features = self.data_bn(features)

        features = features.view(
            batch_size,
            persons,
            num_joints,
            channels,
            frames,
        )
        features = (
            features
            .permute(0, 1, 3, 4, 2)
            .contiguous()
            .view(batch_size * persons, channels, frames, num_joints)
        )

        for stage in self.stages:
            features = stage(features)

        features = self.temporal_pooling(
            features,
            sequence_lengths,
            options={"dim": 2},
        )
        pyramid_features = [
            self.semantic_pyramid_pooling(features),
            self.semantic_pyramid_pooling(features, part=1),
            self.semantic_pyramid_pooling(features, part=2),
            self.semantic_pyramid_pooling(features, part=4),
        ]
        return torch.cat(pyramid_features, dim=-1)

class PhyperGait(BaseModel):
    """Collaborative physical--hypergraph gait-recognition framework."""

    def build_network(self, model_cfg):
        channel_schedule = model_cfg['in_channels']
        num_classes = model_cfg['num_class']
        num_heads = model_cfg.get('num_heads', 1)
        top_k = model_cfg.get('top_k', 5)
        use_part_prior = model_cfg.get('use_part_prior', True)
        part_prior_scale = model_cfg.get('part_prior_scale', 0.4)
        use_relation_importance = model_cfg.get(
            'use_relation_importance', True
        )
        distance_metric = model_cfg.get('distance_metric', 'gated')

        stream_kwargs = dict(
            channel_schedule=channel_schedule,
            input_channels=2,
            num_heads=num_heads,
            top_k=top_k,
            use_part_prior=use_part_prior,
            part_prior_scale=part_prior_scale,
            use_relation_importance=use_relation_importance,
            distance_metric=distance_metric,
        )

        self.joint_stream = PhyperGaitStream(**stream_kwargs)
        self.bone_stream = PhyperGaitStream(**stream_kwargs)
        self.velocity_stream = PhyperGaitStream(**stream_kwargs)
        total_parts = 33

        self.separate_fcs = SeparateFCs(
            parts_num=total_parts,
            in_channels=channel_schedule[-1],
            out_channels=channel_schedule[-1]
        )

        self.separate_bn_necks = SeparateBNNecks(
            class_num=num_classes,
            in_channels=channel_schedule[-1],
            parts_num=total_parts
        )

    def forward(self, inputs):
        input_sequences, labels, _, _, sequence_lengths = inputs

        skeleton_sequence = input_sequences[0]

        if len(skeleton_sequence.size()) == 4:
            skeleton_sequence = skeleton_sequence.unsqueeze(-1)

        pose = skeleton_sequence
        batch_size, channels, frames, num_joints, persons = (
            skeleton_sequence.size()
        )

        del input_sequences
        joint_input = skeleton_sequence[:, 0:2, ...]
        bone_input = skeleton_sequence[:, 8:10, ...]
        velocity_input = skeleton_sequence[:, 4:6, ...]

        joint_features = self.joint_stream(
            joint_input, sequence_lengths
        )
        bone_features = self.bone_stream(
            bone_input, sequence_lengths
        )
        velocity_features = self.velocity_stream(
            velocity_input, sequence_lengths
        )

        multi_stream_features = torch.cat(
            [joint_features, bone_features, velocity_features],
            dim=-1,
        )

        triplet_embeddings = self.separate_fcs(multi_stream_features)
        inference_embeddings, class_logits = self.separate_bn_necks(
            triplet_embeddings
        )

        training_feat = {
            'triplet': {
                'embeddings': triplet_embeddings,
                'labels': labels
            },
            'softmax': {
                'logits': class_logits,
                'labels': labels
            },
        }

        return {
            'training_feat': training_feat,
            'visual_summary': {
                'image/sils': (
                    pose.permute(0, 2, 4, 3, 1)
                    .contiguous()
                    .view(
                        batch_size * frames,
                        persons,
                        num_joints,
                        channels,
                    )
                ),
            },
            'inference_feat': {
                'embeddings': inference_embeddings,
            },
        }
