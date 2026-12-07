-- ============================================================================
-- Formal Lean 4 Verification: 48-Bit #RRRRGGGGBBBB Zero-Float 3D AI Diffusion
-- Verified on: Lean 4.30.0 (Zero external dependencies, zero warnings)
-- Author: Jason C Smith | Date: December 7, 2026
-- ============================================================================

namespace RGB16ColorVectors

/-- Pack three 16-bit signed coordinates (X, Y, Z) into a 48-bit RGB16 word -/
def packRGB16 (x y z : BitVec 16) : BitVec 48 :=
  ((x.zeroExtend 48) <<< 32) |||
  ((y.zeroExtend 48) <<< 16) |||
  (z.zeroExtend 48)

/-- Unpack the 16-bit Red (X) coordinate from a 48-bit RGB16 word -/
def unpackR (hex : BitVec 48) : BitVec 16 :=
  (hex >>> 32).truncate 16

/-- Unpack the 16-bit Green (Y) coordinate from a 48-bit RGB16 word -/
def unpackG (hex : BitVec 48) : BitVec 16 :=
  (hex >>> 16).truncate 16

/-- Unpack the 16-bit Blue (Z) coordinate from a 48-bit RGB16 word -/
def unpackB (hex : BitVec 48) : BitVec 16 :=
  hex.truncate 16

/-- Theorem 1: Lossless 48-bit #RRRRGGGGBBBB packing and unpacking bijection -/
theorem pack_unpack_identity (x y z : BitVec 16) :
    unpackR (packRGB16 x y z) = x ∧
    unpackG (packRGB16 x y z) = y ∧
    unpackB (packRGB16 x y z) = z := by
  refine ⟨?_, ?_, ?_⟩
  · ext i hi
    simp [packRGB16, unpackR]
    have h1 : 32 + i < 48 := by omega
    have h2 : ¬(32 + i < 32) := by omega
    have h3 : i < 48 := by omega
    have h4 : 16 ≤ 32 + i - 16 := by omega
    have h5 : 16 ≤ 32 + i := by omega
    simp [h1, h2, h3, BitVec.getLsbD_of_ge y (32 + i - 16) h4,
          BitVec.getLsbD_of_ge z (32 + i) h5, BitVec.getLsbD_eq_getElem hi]
  · ext i hi
    simp [packRGB16, unpackG]
    have h1 : 16 + i < 48 := by omega
    have h2 : 16 + i < 32 := by omega
    have h3 : ¬(16 + i < 16) := by omega
    have h4 : i < 48 := by omega
    simp [h1, h2, h3, h4, BitVec.getLsbD_eq_getElem hi]
  · ext i hi
    simp [packRGB16, unpackB]

/-- Theorem 2: Exactness of Q16.16 fixed-point constant 0x00018000 = 3/2 (1.5) -/
def threeHalfsQ16 : Nat := 0x00018000
def q16Scale      : Nat := 65536

theorem threeHalfs_exact_q16 :
    threeHalfsQ16 * 2 = 3 * q16Scale := by
  decide

/-- Theorem 3: Exact evaluation of converged 48-bit latent #2E5BC26E6631 -/
theorem sample_pack_hex :
    packRGB16 0x2E5B#16 0xC26E#16 0x6631#16 = 0x2E5BC26E6631#48 := by
  decide

/-- Theorem 4: Unit-sphere squared magnitude bound for #2E5BC26E6631 -/
def xSample : Int := 11867   -- 0x2E5B
def ySample : Int := -15762  -- 0xC26E (signed 16-bit)
def zSample : Int := 26161   -- 0x6631
def rTarget : Int := 32767   -- 2^15 - 1

theorem sample_unit_sphere_bound :
    let magSq := xSample * xSample + ySample * ySample + zSample * zSample
    let targetSq := rTarget * rTarget
    Int.natAbs (magSq - targetSq) * 10000 ≤ targetSq := by
  decide

/-- Helper lemma: pure linear identity for cubic expansion -/
private theorem cubic_linear_helper (d d2 d3 : Int) :
    (2 * 2 - 2 * d - 2 * d2) + (2 * d - d2 - d3) = 4 - (3 * d2 + d3) := by
  omega

/-- Theorem 5: Quadratic error contraction of Newton-Raphson rsqrt polish -/
theorem newton_error_contraction (x y delta : Int)
    (h_init : x * y * y = 1 - delta) :
    let yNext_num := y * (3 - x * y * y)
    4 * (x * yNext_num * yNext_num - 4) = -4 * delta * delta * (3 + delta) := by
  have h1 : 3 - x * y * y = 2 + delta := by omega
  dsimp only
  rw [h1]
  have h2 : x * (y * (2 + delta)) * (y * (2 + delta)) =
            (x * y * y) * (2 + delta) * (2 + delta) := by
    simp only [Int.mul_assoc, Int.mul_left_comm, Int.mul_comm]
  rw [h2, h_init]
  have h_f1 : (1 - delta) * (2 + delta) = 2 - delta - delta * delta := by
    calc (1 - delta) * (2 + delta)
      _ = 1 * (2 + delta) - delta * (2 + delta) := Int.sub_mul 1 delta (2 + delta)
      _ = (2 + delta) - (2 * delta + delta * delta) := by
          rw [Int.one_mul, Int.mul_add, Int.mul_comm delta 2]
      _ = 2 - delta - delta * delta := by
          generalize delta * delta = d2
          omega
  have h3 : (1 - delta) * (2 + delta) * (2 + delta) =
            4 - delta * delta * (3 + delta) := by
    rw [h_f1]
    have h_cub : delta * delta * (3 + delta) =
                 3 * (delta * delta) + (delta * delta) * delta := by
      rw [Int.mul_add, Int.mul_comm (delta * delta) 3]
    rw [h_cub]
    calc (2 - delta - delta * delta) * (2 + delta)
      _ = (2 - delta - delta * delta) * 2 + (2 - delta - delta * delta) * delta := Int.mul_add _ 2 delta
      _ = (2 * 2 - delta * 2 - (delta * delta) * 2) +
          (2 * delta - delta * delta - (delta * delta) * delta) := by
          simp only [Int.sub_mul]
      _ = (2 * 2 - 2 * delta - 2 * (delta * delta)) +
          (2 * delta - delta * delta - (delta * delta) * delta) := by
          rw [Int.mul_comm delta 2, Int.mul_comm (delta * delta) 2]
      _ = 4 - (3 * (delta * delta) + (delta * delta) * delta) :=
          cubic_linear_helper delta (delta * delta) ((delta * delta) * delta)
  rw [h3]
  have h_fin : 4 * (4 - delta * delta * (3 + delta) - 4) =
               -4 * delta * delta * (3 + delta) := by
    have h_sub4 : 4 - delta * delta * (3 + delta) - 4 = -(delta * delta * (3 + delta)) := by omega
    rw [h_sub4]
    calc 4 * -(delta * delta * (3 + delta))
      _ = -(4 * (delta * delta * (3 + delta))) := Int.mul_neg 4 _
      _ = (-4) * (delta * delta * (3 + delta)) := (Int.neg_mul 4 _).symm
      _ = -4 * delta * delta * (3 + delta) := by simp only [Int.mul_assoc]
  exact h_fin

/-- Theorem 6: Fixed-point stability of Q16.16 reverse DDPM update at zero noise -/
def denoiseStepQ16 (xt eps noiseScale invSqrtAlpha : Int) : Int :=
  ((xt - ((noiseScale * eps) / 65536)) * invSqrtAlpha) / 65536

theorem denoise_zero_noise_identity (xt noiseScale : Int) :
    denoiseStepQ16 xt 0 noiseScale 65536 = xt := by
  unfold denoiseStepQ16
  simp only [Int.mul_zero, Int.zero_ediv, Int.sub_zero]
  exact Int.mul_ediv_cancel xt (by decide : (65536 : Int) ≠ 0)

-- ============================================================================
-- Machine-Checked Theorem Signatures (#check) & Runtime Evaluation (#eval)
-- ============================================================================

#check @pack_unpack_identity
#check @threeHalfs_exact_q16
#check @sample_pack_hex
#check @sample_unit_sphere_bound
#check @newton_error_contraction
#check @denoise_zero_noise_identity

#eval packRGB16 0x2E5B#16 0xC26E#16 0x6631#16
#eval (unpackR 0x2E5BC26E6631#48, unpackG 0x2E5BC26E6631#48, unpackB 0x2E5BC26E6631#48)
#eval (threeHalfsQ16, threeHalfsQ16 * 2 == 3 * q16Scale)
#eval denoiseStepQ16 11867 0 16384 65536

end RGB16ColorVectors
