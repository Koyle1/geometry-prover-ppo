import Std

-- Pullback of differential forms commutes with product, sum and differentiation
structure Laws (V : Type) where
  wedge : V → V → V
  plus : V → V → V
  extD : V → V
  neg : V → V
  pull : V → V
  rule_wedge : ∀ x y, (pull (wedge x y)) = (wedge (pull x) (pull y))
  rule_plus : ∀ x y, (pull (plus x y)) = (plus (pull x) (pull y))
  rule_extD : ∀ x, (pull (extD x)) = (extD (pull x))
  rule_neg : ∀ x, (pull (neg x)) = (neg (pull x))

-- BASE · pullback_test_007 · seed 41 · draw 2
theorem candidate {V : Type} (p : Laws V) (x y z : V) : (p.pull (p.extD (p.wedge (p.wedge x (p.wedge y z)) (p.neg (p.neg x))))) = (p.extD (p.wedge (p.wedge (p.pull x) (p.wedge (p.pull y) (p.pull z))) (p.neg (p.neg (p.pull x))))) := by
  simp [p.rule_wedge, p.rule_plus, p.rule_neg, p.rule_extD]
  <;> rfl

#print axioms candidate
