import Std

-- Algebraic identities for a connection on vector fields.
variable {V : Type} [Zero V] [Sub V]

def torsion (D bracket : V → V → V) (x y : V) : V :=
  (D x y - D y x) - bracket x y

def curvature (D bracket : V → V → V) (x y z : V) : V :=
  (D x (D y z) - D y (D x z)) - D (bracket x y) z

def ParallelField (D : V → V → V) (z : V) : Prop :=
  ∀ x, D x z = 0

def TorsionFree (D bracket : V → V → V) : Prop :=
  ∀ x y, D x y - D y x = bracket x y
