import Std

-- A sequence of spaces of forms with consecutive exterior derivatives.
structure ComplexOfForms (A B C : Type) [Zero B] [Zero C] where
  d₀ : A → B
  d₁ : B → C
  squareZero : ∀ a, d₁ (d₀ a) = 0

variable {A B C : Type} [Zero B] [Zero C]

def ExactForm (E : ComplexOfForms A B C) (b : B) : Prop :=
  ∃ a, E.d₀ a = b

def ClosedForm (E : ComplexOfForms A B C) (b : B) : Prop :=
  E.d₁ b = 0
