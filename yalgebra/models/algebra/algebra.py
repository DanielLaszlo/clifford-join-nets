import torch


class Algebra:
    dim: int

    def embed(self, tensor: torch.Tensor, tensor_index: torch.Tensor):
        """ """
        mv = torch.zeros(
            *tensor.shape[:-1], 2**self.dim, device=tensor.device, dtype=tensor.dtype
        )

        mv[..., tensor_index] = tensor
        return mv

    @property
    def n_subspaces(self):
        return self.dim + 1
