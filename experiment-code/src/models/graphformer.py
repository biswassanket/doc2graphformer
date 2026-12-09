import torch
import torch.nn as nn

# 1. Graphformer Backbone Components


class GraphformerLayer(nn.Module):
    def __init__(self, hidden_dim, num_heads, dropout=0.1):
        super(GraphformerLayer, self).__init__()
        # We use PyTorch's MultiheadAttention (expects input shape: (batch, seq_len, embed_dim))
        self.self_attn = nn.MultiheadAttention(
            embed_dim=hidden_dim, num_heads=num_heads, dropout=dropout, batch_first=True
        )
        self.norm1 = nn.LayerNorm(hidden_dim)
        self.norm2 = nn.LayerNorm(hidden_dim)
        self.ffn = nn.Sequential(
            nn.Linear(hidden_dim, hidden_dim * 4),
            nn.ReLU(),
            nn.Linear(hidden_dim * 4, hidden_dim),
        )
        self.dropout = nn.Dropout(dropout)

    def forward(self, x, attn_mask):
        # x: (N, hidden_dim); we assume batch size 1 so we add a batch dimension.
        x_seq = x.unsqueeze(0)
        if attn_mask is not None:
            # Expand attn_mask from (1, N, N) to (num_heads, N, N)
            attn_mask = attn_mask.expand(self.self_attn.num_heads, -1, -1)
        attn_output, _ = self.self_attn(x_seq, x_seq, x_seq, attn_mask=attn_mask)
        attn_output = attn_output.squeeze(0)  # back to (N, hidden_dim)
        x = self.norm1(x + self.dropout(attn_output))
        ffn_output = self.ffn(x)
        x = self.norm2(x + self.dropout(ffn_output))
        return x


class Graphformer(nn.Module):
    def __init__(self, input_dim, hidden_dim, num_layers, num_heads, dropout=0.1):
        super(Graphformer, self).__init__()
        self.embedding = nn.Linear(input_dim, hidden_dim)
        self.layers = nn.ModuleList(
            [
                GraphformerLayer(hidden_dim, num_heads, dropout=dropout)
                for _ in range(num_layers)
            ]
        )
        self.norm = nn.LayerNorm(hidden_dim)

    def forward(self, node_features, attn_mask):
        # node_features: (N, input_dim)
        h = self.embedding(node_features)  # (N, hidden_dim)
        for layer in self.layers:
            h = layer(h, attn_mask)
        h = self.norm(h)
        return h


# 2. PEneo-inspired Task-Specific Heads


# (A) Line Extraction Head (Node Classification)
class LineExtractor(nn.Module):
    def __init__(self, hidden_dim, num_node_classes):
        super(LineExtractor, self).__init__()
        self.classifier = nn.Linear(hidden_dim, num_node_classes)

    def forward(self, node_repr):
        # node_repr: (N, hidden_dim)
        return self.classifier(node_repr)  # (N, num_node_classes)


# (B) Entity Linking Head (Edge Classification)
class EntityLinker(nn.Module):
    def __init__(self, hidden_dim, num_edge_classes, dropout=0.1):
        super(EntityLinker, self).__init__()
        self.mlp = nn.Sequential(
            nn.Linear(hidden_dim * 2, hidden_dim),
            nn.ReLU(),
            nn.Dropout(dropout),
            nn.Linear(hidden_dim, num_edge_classes),
        )

    def forward(self, g, node_repr):
        with g.local_scope():
            # Get edge indices from the graph
            src, dst = g.edges()
            h_src = node_repr[src]
            h_dst = node_repr[dst]
            edge_input = torch.cat([h_src, h_dst], dim=1)
            return self.mlp(edge_input)  # (num_edges, num_edge_classes)


# (C) Line Grouping Head (Edge Classification for grouping nodes into one entity)
class LineGrouper(nn.Module):
    def __init__(self, hidden_dim, num_grouping_classes, dropout=0.1):
        super(LineGrouper, self).__init__()
        self.mlp = nn.Sequential(
            nn.Linear(hidden_dim * 2, hidden_dim),
            nn.ReLU(),
            nn.Dropout(dropout),
            nn.Linear(hidden_dim, num_grouping_classes),
        )

    def forward(self, g, node_repr):
        with g.local_scope():
            src, dst = g.edges()
            h_src = node_repr[src]
            h_dst = node_repr[dst]
            edge_input = torch.cat([h_src, h_dst], dim=1)
            return self.mlp(edge_input)  # (num_edges, num_grouping_classes)


# 3. Combined GraphformerPEneo Model


class GraphformerPEneo(nn.Module):
    def __init__(
        self,
        input_dim,
        hidden_dim,
        num_layers,
        num_heads,
        num_node_classes,
        num_edge_classes,
        num_grouping_classes,
        dropout=0.1,
    ):
        super(GraphformerPEneo, self).__init__()
        self.backbone = Graphformer(
            input_dim, hidden_dim, num_layers, num_heads, dropout
        )
        self.line_extractor = LineExtractor(
            hidden_dim, num_node_classes
        )  # For line extraction
        self.entity_linker = EntityLinker(
            hidden_dim, num_edge_classes, dropout
        )  # For entity linking
        self.line_grouper = LineGrouper(
            hidden_dim, num_grouping_classes, dropout
        )  # For line grouping

    def forward(self, g, node_features, attn_mask):
        # Compute shared node representations
        node_repr = self.backbone(node_features, attn_mask)  # (N, hidden_dim)

        # Compute predictions for nodes and edges
        line_logits = self.line_extractor(node_repr)  # (N, num_node_classes)
        edge_logits = self.entity_linker(g, node_repr)  # (E, num_edge_classes)
        grouping_logits = self.line_grouper(g, node_repr)  # (E, num_grouping_classes)

        return line_logits, grouping_logits, edge_logits
