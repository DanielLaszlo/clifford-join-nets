import math

from loguru import logger

import torch
from torch import Tensor
from torch.nn import MSELoss, Parameter, Sequential, Module

from yalgebra.dataclasses import nn_dataclass, postinitfield
from yalgebra.models.algebra.algebra import Algebra
from yalgebra.models.algebra.metric.basis import Blades, ShortLexBasis
from yalgebra.models.algebra.metric.products import (
    LinearMap,
    MultiplicationTable,
    RightComplementDual,
)
from yalgebra.models.layers.gp_join import (
    FullyConnectedSteerableGeometricProductJoinLayer,
)
from yalgebra.models.layers.join import FullyConnectedSteerableJoinLayer
from yalgebra.models.layers.linear import MVLinear
from yalgebra.models.layers.gp import FullyConnectedSteerableGeometricProductLayer

from .base import Loss


@nn_dataclass
class WedgeAndBias(Module):
    algebra: Algebra

    wedge: MultiplicationTable = postinitfield()
    bias: Parameter = postinitfield()
    loss: MSELoss = postinitfield()

    def __post_init__(self):
        self.wedge = self.algebra.geometric_product.construct_omt()
        self.bias = Parameter(torch.ones(1))
        self.loss = MSELoss(reduction="none")

    def forward(self, mv: Tensor, target: Tensor):
        y = self.wedge(mv[:, 0], mv[:, 1]) + self.bias
        loss = self.loss(y, target)

        return loss.mean(), Loss(loss)

    def forward_no_loss(self, mv: Tensor):
        y = self.wedge(mv[:, 0], mv[:, 1]) + self.bias
        return y


@nn_dataclass
class FCGPWrapper(Module):
    algebra: Algebra

    fcgp: FullyConnectedSteerableGeometricProductLayer = postinitfield()
    loss: MSELoss = postinitfield()

    def __post_init__(self):
        in_features = 2
        out_features = 1

        self.fcgp = FullyConnectedSteerableGeometricProductLayer(
            self.algebra,
            in_features,
            out_features,
            use_per_subspace_weights=False,
        )
        self.loss = MSELoss(reduction="none")

    def forward(self, mv: Tensor, target: Tensor):
        y = self.fcgp.forward(mv)
        loss = self.loss(y, target)

        return loss.mean(), Loss(loss)


@nn_dataclass
class FCGPDual(Module):
    algebra: Algebra

    fcgp: FullyConnectedSteerableGeometricProductLayer = postinitfield()
    loss: MSELoss = postinitfield()

    def __post_init__(self):
        in_features = 1
        out_features = 1

        self.fcgp = FullyConnectedSteerableGeometricProductLayer(
            self.algebra, in_features, out_features
        )
        self.loss = MSELoss(reduction="none")

    def forward(self, mv: Tensor, target: Tensor):
        y = self.fcgp.forward(mv)
        loss = self.loss(y, target)

        return loss.mean(), Loss(loss)


@nn_dataclass
class FCGPDualExplicitPseudoscalar(Module):
    algebra: Algebra

    model: FullyConnectedSteerableGeometricProductLayer = postinitfield()
    loss: MSELoss = postinitfield()
    pseudoscalar: Blades = postinitfield()

    def __post_init__(self):
        in_features = 2
        out_features = 1

        self.model = FullyConnectedSteerableGeometricProductLayer(
            self.algebra, in_features, out_features
        )
        self.pseudoscalar = Blades.from_basis_blade(self.algebra.basis.pseudoscalar)

        self.loss = MSELoss(reduction="none")

    def forward(self, mv: Tensor, target: Tensor):
        ones = torch.ones(*mv.shape[:-1], 1, device=mv.device, dtype=mv.dtype)
        pseudoscalar = self.algebra.basis.embed(ones, self.pseudoscalar)

        mv_ps = torch.concatenate([mv, pseudoscalar], dim=-2)

        y = self.model.forward(mv_ps)
        loss = self.loss(y, target)

        return loss.mean(), Loss(loss)


@nn_dataclass
class FCGPPseudoscalar(Module):
    algebra: Algebra

    model: FullyConnectedSteerableGeometricProductLayer = postinitfield()
    loss: MSELoss = postinitfield()

    def __post_init__(self):
        in_features = 1
        out_features = 1

        self.model = FullyConnectedSteerableGeometricProductLayer(
            self.algebra, in_features, out_features
        )

        self.loss = MSELoss(reduction="none")

    def forward(self, mv: Tensor, target: Tensor):
        y = self.model.forward(mv)
        loss = self.loss(y, target)

        return loss.mean(), Loss(loss)


@nn_dataclass
class GatedDual(Module):
    basis: ShortLexBasis

    dual: LinearMap = postinitfield()
    undual: LinearMap = postinitfield()

    gate: Parameter = postinitfield()

    def __post_init__(self):
        self.dual = RightComplementDual(self.basis).mapping
        self.undual = self.dual.inverse()
        self.gate = Parameter(torch.ones(2))

    def forward(self, mv: Tensor):
        mv_d = self.dual.forward(mv)
        y = self.gate[0] * mv + self.gate[1] * mv_d
        return y

    def forward_inverse(self, mv: Tensor):
        mv_d = self.undual.forward(mv)
        y = self.gate[0] * mv + self.gate[1] * mv_d
        return y


@nn_dataclass
class FCGPDualGated(Module):
    """
    In this layer we provide the fcgp with both the multivector and the dual of the multivector, with a simple gating mechanism

    """

    algebra: Algebra

    gated_dual: GatedDual = postinitfield()
    fcgp: FullyConnectedSteerableGeometricProductLayer = postinitfield()

    loss: MSELoss = postinitfield()

    def __post_init__(self):
        in_features = 1
        out_features = 1

        self.gated_dual = GatedDual(self.algebra.basis)
        self.fcgp = FullyConnectedSteerableGeometricProductLayer(
            self.algebra, in_features, out_features
        )
        self.loss = MSELoss(reduction="none")

    def forward(self, mv: Tensor, target: Tensor):
        gated = self.gated_dual.forward(mv)
        y = self.fcgp.forward(gated)
        loss = self.loss(y, target)

        return loss.mean(), Loss(loss)


@nn_dataclass
class JoinByDualWedgeDual(Module):
    """
    In this layer we provide the fcgp with both the multivector and the dual of the multivector, with a simple gating mechanism

    """

    algebra: Algebra

    gated_dual: GatedDual = postinitfield()
    fcgp: FullyConnectedSteerableGeometricProductLayer = postinitfield()

    loss: MSELoss = postinitfield()

    def __post_init__(self):
        in_features = 2
        out_features = 1

        self.gated_dual = GatedDual(self.algebra.basis)
        self.fcgp = FullyConnectedSteerableGeometricProductLayer(
            self.algebra, in_features, out_features
        )
        self.loss = MSELoss(reduction="none")

    def forward(self, mv: Tensor, target: Tensor):
        gated = self.gated_dual.forward(mv)
        y = self.fcgp.forward(gated)
        z = self.gated_dual.forward_inverse(y)
        loss = self.loss(z, target)

        return loss.mean(), Loss(loss)


@nn_dataclass
class ExplicitJoin(Module):
    """
    In this layer we provide the fcgp with both the multivector and the dual of the multivector, with a simple gating mechanism

    """

    algebra: Algebra

    fcj: FullyConnectedSteerableJoinLayer = postinitfield()

    loss: MSELoss = postinitfield()

    def __post_init__(self):
        in_features = 2
        out_features = 1

        self.fcj = FullyConnectedSteerableJoinLayer(
            self.algebra, in_features, out_features
        )
        self.loss = MSELoss(reduction="none")

    def forward(self, mv: Tensor, target: Tensor):
        y = self.fcj.forward(mv)
        loss = self.loss(y, target)

        return loss.mean(), Loss(loss)


@nn_dataclass
class ExplicitJoinAndGp(Module):
    """
    In this layer we provide the fcgp with both the multivector and the dual of the multivector, with a simple gating mechanism

    """

    algebra: Algebra

    fcj: FullyConnectedSteerableGeometricProductJoinLayer = postinitfield()

    loss: MSELoss = postinitfield()

    def __post_init__(self):
        in_features = 2
        out_features = 1

        self.fcj = FullyConnectedSteerableGeometricProductJoinLayer(
            self.algebra, in_features, out_features
        )
        self.loss = MSELoss(reduction="none")

    def forward(self, mv: Tensor, target: Tensor):
        y = self.fcj.forward(mv)
        loss = self.loss(y, target)

        return loss.mean(), Loss(loss)


@nn_dataclass
class WeightedGP(Module):
    algebra: Algebra

    in_features: int = postinitfield()
    out_features: int = postinitfield()
    linear: MVLinear = postinitfield()
    weight: Parameter = postinitfield()
    loss: MSELoss = postinitfield()

    def __post_init__(self):
        self.in_features = 2
        self.out_features = 1

        self.weight = Parameter(self.init_weight())

        self.linear = MVLinear(self.algebra, self.in_features, self.in_features)

        self.loss = MSELoss(reduction="none")

    def init_weight(self):
        # TODO: Is this initialization valid?
        n_blades = self.algebra.n_blades
        weight = torch.empty(
            self.in_features,
            self.out_features,
            n_blades,
            n_blades,
            n_blades,
        )

        _ = torch.nn.init.normal_(
            weight, std=1 / math.sqrt(self.in_features * self.algebra.n_subspaces)
        )

        return weight

    def forward(self, mv: Tensor, target: Tensor):
        w = self.weight * self.algebra.geometric_product.multiplication_table.cayley
        right = self.linear(mv)
        y = torch.einsum("bni,nmijk,bnk->bmj", mv, w, right)

        """
        this is just the steerable geometric product of two multivectors (encoded as two channels), batchwise
        'bi,ijk,bk->bj', mv[:, 0], w, mv[:, 1]

        next, we want to allow for interactions between any of the channels of mv
        ab,bc,cd->ad

        ni,nijk,mj->nk
        """

        """
        ('i, ijk, k->j', mv, cayley, mv) - this is just the geometric product mv@mv, where mv is a single multivector
        but we also want to encode interactions between channels
        ('ni, omnijk, mk->oj', mv, G, mv) - this is just the elementwise geometric product mv@mv
        """

        loss = self.loss(y, target)

        return loss.mean(), Loss(loss)

    def visualize_weights(self):
        import napari

        viewer = napari.Viewer()
        logger.info(f"Weight shape: {self.weight.shape}")

        weight = (
            (self.weight * self.algebra.geometric_product.multiplication_table.cayley)
            .cpu()
            .detach()
            .numpy()
        )
        viewer.add_image(weight)

        linear = self.linear.weight.cpu().detach().numpy()
        image_layer = viewer.add_image(linear)

        wedge = self.algebra.geometric_product.construct_omt().cayley.cpu().numpy()
        viewer.add_image(wedge)

        napari.run()


@nn_dataclass
class SimpleMLP(Module):
    algebra: Algebra

    in_features: int = 3
    hidden_features: int = 32
    num_layers: int = 6
    out_features: int = 1

    net: Sequential = postinitfield()
    loss: MSELoss = postinitfield()

    def __post_init__(self):
        first_layer = FullyConnectedSteerableGeometricProductLayer(
            algebra=self.algebra,
            in_features=self.in_features,
            out_features=self.out_features,
        )
        self.net = Sequential(first_layer)
        self.loss = MSELoss(reduction="none")

    def forward(self, mv: Tensor, target: Tensor) -> tuple[Tensor, Loss]:
        predictions: Tensor = self.net(mv)
        loss: Tensor = self.loss(predictions, target)

        return loss.mean(), Loss(loss)


def simple_mlp(algebra: Algebra, wedge: MultiplicationTable):
    from icecream import ic

    model = SimpleMLP(algebra=algebra, in_features=2, out_features=1)
    ic(model)

    input_mv = torch.randn(8, 2, 16)

    target = wedge.multiply(input_mv[:, 0], input_mv[:, 1]).unsqueeze(-2)
    loss: Loss = model(input_mv, target)

    ic(loss)

    ic(list(model.parameters()))


def weighted_gp(algebra: Algebra, wedge: MultiplicationTable):
    from icecream import ic

    model = WeightedGP(algebra)

    ic(model)

    B = 32
    input_mv = torch.randn(B, 2, algebra.n_blades)
    target = wedge.multiply(input_mv[:, 0], input_mv[:, 1]).unsqueeze(-2)

    loss = model(input_mv, target)
    ic(loss)


if __name__ == "__main__":
    from yalgebra.models.algebra.metric.basis import ShortLexBasis
    from yalgebra.models.algebra.metric.products import GeometricProduct

    signature = (0, 1, 1)
    algebra = Algebra(signature)

    basis = ShortLexBasis(signature)
    gp = GeometricProduct(basis)

    wedge = gp.construct_omt()

    # simple_mlp(algebra, wedge)
    weighted_gp(algebra, wedge)
