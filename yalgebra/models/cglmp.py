from dataclasses import dataclass


@dataclass
class O3CGMLP:
    hidden_features: int
    num_layers: int
