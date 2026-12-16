import Std

-- Transport of vector fields by a connection-preserving map
structure Laws (V : Type) where
  bracket : V → V → V
  cov : V → V → V
  curv : V → V → V → V
  neg : V → V
  push : V → V
  rule_bracket : ∀ x y, (push (bracket x y)) = (bracket (push x) (push y))
  rule_cov : ∀ x y, (push (cov x y)) = (cov (push x) (push y))
  rule_curv : ∀ x y z, (push (curv x y z)) = (curv (push x) (push y) (push z))
  rule_neg : ∀ x, (push (neg x)) = (neg (push x))

-- PPO · pushforward_test_010 · seed 41 · draw 1
theorem candidate {V : Type} (p : Laws V) (x y z : V) : (p.push (p.curv x (p.neg y) (p.curv z (p.cov x (p.cov y z)) (p.neg x)))) = (p.curv (p.push x) (p.neg (p.push y)) (p.curv (p.push z) (p.cov (p.push x) (p.cov (p.push y) (p.push z))) (p.neg (p.push x)))) := by
  simp [p.rule_curv, p.rule_cov, p.rule_neg]

#print axioms candidate
