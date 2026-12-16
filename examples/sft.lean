import Std

-- Move sums and compositions of endomorphisms across a metric pairing
structure Laws (V : Type) where
  compose : V → V → V
  plus : V → V → V
  minus : V → V → V
  adj : V → V
  rule_compose : ∀ x y, (adj (compose x y)) = (compose (adj y) (adj x))
  rule_plus : ∀ x y, (adj (plus x y)) = (plus (adj x) (adj y))
  rule_minus : ∀ x y, (adj (minus x y)) = (minus (adj x) (adj y))
  rule_adj : ∀ x, (adj (adj x)) = x

-- SFT · adjoint_test_003 · seed 41 · draw 3
theorem candidate {V : Type} (p : Laws V) (x y z : V) : (p.adj (p.adj (p.adj (p.minus x (p.compose y (p.compose (p.plus z x) y)))))) = (p.adj (p.minus x (p.compose y (p.compose (p.plus z x) y)))) := by
  simp [p.rule_adj]

#print axioms candidate
