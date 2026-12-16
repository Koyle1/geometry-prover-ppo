import Std

-- Lie derivative on forms is a derivation and commutes with d
structure Laws (V : Type) where
  wedge : V → V → V
  add : V → V → V
  d : V → V
  neg : V → V
  lie : V → V
  rule_wedge : ∀ x y, (lie (wedge x y)) = (add (wedge (lie x) y) (wedge x (lie y)))
  rule_add : ∀ x y, (lie (add x y)) = (add (lie x) (lie y))
  rule_d : ∀ x, (lie (d x)) = (d (lie x))
  rule_neg : ∀ x, (lie (neg x)) = (neg (lie x))

-- GRPO · lie_derivative_test_007 · seed 41 · draw 4
theorem candidate {V : Type} (p : Laws V) (x y z : V) : (p.lie (p.add (p.wedge x y) (p.add z (p.add (p.neg (p.d x)) y)))) = (p.add (p.add (p.wedge (p.lie x) y) (p.wedge x (p.lie y))) (p.add (p.lie z) (p.add (p.neg (p.d (p.lie x))) (p.lie y)))) := by
  simp [p.rule_add, p.rule_wedge, p.rule_d, p.rule_neg]

#print axioms candidate
