import Std

-- Pointwise pullback of a covariant 2-tensor along a tangent map.
abbrev Tensor (V R : Type) := V → V → R

def pull {V W R : Type} (L : V → W) (g : Tensor W R) : Tensor V R :=
  fun u v => g (L u) (L v)

def SymmetricTensor {V R : Type} (g : Tensor V R) : Prop :=
  ∀ u v, g u v = g v u

def AlternatingTensor {V R : Type} [Zero R] (g : Tensor V R) : Prop :=
  ∀ u, g u u = 0

variable {U V W R : Type}
