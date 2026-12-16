import Std

-- A tangent vector acts on scalar test functions at a fixed point.
-- We use only the underlying functional, without the derivation laws.
abbrev Tangent (M R : Type) := (M → R) → R

def push {M N R : Type} (f : M → N) (v : Tangent M R) : Tangent N R :=
  fun φ => v (φ ∘ f)

-- D evaluates a scalar curve's derivative at the chosen parameter.
def velocity {M R : Type} (D : (R → R) → R) (c : R → M) : Tangent M R :=
  fun φ => D (φ ∘ c)

variable {M N P R : Type}
