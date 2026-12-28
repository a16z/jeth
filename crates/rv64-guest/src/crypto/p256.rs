//! RIP-7212 `P256VERIFY` (`0x100`) on Xbigint slots 2 (base field `p`) and 3
//! (group order `n`).
//!
//! Points stay affine because `INVMOD` costs one instruction, the same as
//! `MULMOD`. Double-scalar multiplication `u1·G + u2·Q` runs an interleaved
//! wNAF ladder using a width-8 precomputed odd-multiples table for `G` in
//! `.rodata` and a width-5 on-stack odd-multiples table for `Q`.

#[cfg(target_arch = "riscv64")]
use core::arch::asm;
use core::mem::MaybeUninit;

const BASE: u32 = 2;
const ORDER: u32 = 3;

/// Width of the precomputed generator wNAF table (`G_ODD` holds 64 odd multiples).
const W_G: usize = 8;
const G_TABLE: usize = 1 << (W_G - 2);
const G_MAX_TERMS: usize = DIGITS.div_ceil(W_G);
/// Width of the dynamic public-key wNAF table (8 odd multiples on the stack).
const W_Q: usize = 5;
const Q_TABLE: usize = 1 << (W_Q - 2);
const Q_MAX_TERMS: usize = DIGITS.div_ceil(W_Q);
/// Digits of a 256-bit wNAF expansion, including the possible carry at bit 256.
const DIGITS: usize = 257;

#[derive(Clone, Copy)]
struct NafTerm {
    bit: u16,
    digit: i16,
}

/// Four little-endian `u64` limbs, 8-byte aligned to match the Xbigint port contract.
#[derive(Clone, Copy, Debug, Eq)]
#[repr(C, align(8))]
struct U256([u64; 4]);

// Limb-wise comparison avoids LLVM lowering derived `[u64; 4]` equality to byte-wise `memcmp`.
impl PartialEq for U256 {
    #[inline(always)]
    fn eq(&self, other: &Self) -> bool {
        ((self.0[0] ^ other.0[0])
            | (self.0[1] ^ other.0[1])
            | (self.0[2] ^ other.0[2])
            | (self.0[3] ^ other.0[3]))
            == 0
    }
}

impl U256 {
    #[inline(always)]
    const fn is_zero(&self) -> bool {
        (self.0[0] | self.0[1] | self.0[2] | self.0[3]) == 0
    }
}

const ZERO: U256 = U256([0; 4]);
// Xbigint slots 2 and 3, in little-endian limbs.
const P: U256 = U256([
    0xffff_ffff_ffff_ffff,
    0x0000_0000_ffff_ffff,
    0,
    0xffff_ffff_0000_0001,
]);
const N: U256 = U256([
    0xf3b9_cac2_fc63_2551,
    0xbce6_faad_a717_9e84,
    0xffff_ffff_ffff_ffff,
    0xffff_ffff_0000_0000,
]);

// Statics rather than consts so Xbigint operands address `.rodata` directly
// instead of materializing four limbs onto the stack per call.
static TWO: U256 = U256([2, 0, 0, 0]);
static THREE: U256 = U256([3, 0, 0, 0]);
/// `3/2 mod P`, so doubling slopes `(3/2)·(x² − 1)·y⁻¹` avoid a separate `/2`.
static THREE_HALVES: U256 = U256([
    0x0000_0000_0000_0001,
    0x0000_0000_8000_0000,
    0x8000_0000_0000_0000,
    0x7fff_ffff_8000_0000,
]);
/// `P − 1`, used to negate a field element with a single 1-row `MULMOD`.
static P_MINUS_1: U256 = U256([
    0xffff_ffff_ffff_fffe,
    0x0000_0000_ffff_ffff,
    0,
    0xffff_ffff_0000_0001,
]);
/// `P − b mod P`, so the on-curve check computes `x³ − 3x + b` via `sub_p`.
const NEG_B: U256 = U256([
    0xc431_c3c1_d82d_9fb4,
    0x9ae2_f950_33ac_4f09,
    0x4c14_42aa_8967_7943,
    0xa539_ca26_55c5_6c19,
]);

#[derive(Clone, Copy)]
struct Affine {
    x: U256,
    y: U256,
}

const fn affine(x: [u64; 4], y: [u64; 4]) -> Affine {
    Affine {
        x: U256(x),
        y: U256(y),
    }
}

/// Precomputed odd multiples `(2i + 1)·G` for `i < 64` (width-8 wNAF).
static G_ODD: [Affine; G_TABLE] = [
    affine(
        [
            0xf4a1_3945_d898_c296,
            0x7703_7d81_2deb_33a0,
            0xf8bc_e6e5_63a4_40f2,
            0x6b17_d1f2_e12c_4247,
        ],
        [
            0xcbb6_4068_37bf_51f5,
            0x2bce_3357_6b31_5ece,
            0x8ee7_eb4a_7c0f_9e16,
            0x4fe3_42e2_fe1a_7f9b,
        ],
    ),
    affine(
        [
            0xfb41_661b_c6e7_fd6c,
            0xe6c6_b721_efad_a985,
            0xc8f7_ef95_1d4b_f165,
            0x5ecb_e4d1_a633_0a44,
        ],
        [
            0x9a79_b127_a27d_5032,
            0xd82a_b036_384f_b83d,
            0x374b_06ce_1a64_a2ec,
            0x8734_640c_4998_ff7e,
        ],
    ),
    affine(
        [
            0x2155_4a0d_c3d0_33ed,
            0xef8c_82fd_1f5b_e524,
            0xd784_c856_0866_8fdf,
            0x5159_0b7a_5151_40d2,
        ],
        [
            0xd1d0_bb44_fda1_6da4,
            0x0d01_2f00_d4d8_0888,
            0x8ae1_bf36_bf8a_7926,
            0xe0c1_7da8_904a_727d,
        ],
    ),
    affine(
        [
            0x3006_2870_3187_b2a3,
            0x7ef9_f8b8_a80f_ef5b,
            0x25bb_3066_7c01_fb60,
            0x8e53_3b6f_a0bf_7b46,
        ],
        [
            0xc55e_1a86_c1f4_00b4,
            0x53c7_3633_cb04_1b21,
            0x6d06_9f83_a6f5_9000,
            0x73eb_1dbd_e033_1836,
        ],
    ),
    affine(
        [
            0xd79e_8a4b_9094_9ee0,
            0x9e0a_cb8c_2c6d_f8b3,
            0x8789_38d5_1d71_f872,
            0xea68_d7b6_fedf_0b71,
        ],
        [
            0xe85a_224a_4dd0_48fa,
            0x4d71_4fea_a4de_823f,
            0x8701_4a96_4a8e_a0c8,
            0x2a27_44c9_72c9_fce7,
        ],
    ),
    affine(
        [
            0x4333_91d3_74bc_21d1,
            0x1674_2ed0_2550_48bf,
            0x0638_379d_b0c2_1cda,
            0x3ed1_13b7_883b_4c59,
        ],
        [
            0xe2f8_eefc_e82a_3740,
            0x090d_04da_5e98_89da,
            0x24c8_43af_a4f4_c68a,
            0x9099_209a_ccc4_c8a2,
        ],
    ),
    affine(
        [
            0x98e1_5d9d_4607_2c01,
            0x792e_284b_65ea_d58a,
            0x6180_5df2_d85e_e2fc,
            0x177c_837a_e0ac_495a,
        ],
        [
            0x9c43_bbe2_efc7_bfd8,
            0x26ee_14c3_a1fb_4df3,
            0xa240_91ad_b40f_4e72,
            0x63bb_58cd_4ebe_a558,
        ],
    ),
    affine(
        [
            0x6366_8c63_e59b_9d5f,
            0xae03_af92_de3a_0ef1,
            0xadfb_3789_9988_8265,
            0xf045_4dc6_971a_bae7,
        ],
        [
            0x47e5_9cde_0d03_4f36,
            0x2a3b_21ce_75b5_fa3f,
            0x4e65_94e5_1f96_43e6,
            0xb5b9_3ee3_592e_2d1f,
        ],
    ),
    affine(
        [
            0xba1a_bce3_4738_a73e,
            0x5fa6_8678_f0d6_4af8,
            0x9c09_84b6_6f75_301a,
            0x4777_6904_c0f1_cc3a,
        ],
        [
            0x32f7_87ff_71f1_fcdc,
            0x81b2_8044_28d5_733f,
            0x6231_8565_7764_8e83,
            0xaa00_5ee6_b5b9_5728,
        ],
    ),
    affine(
        [
            0xc1fc_7b74_ab03_ed83,
            0x782c_4522_5788_4895,
            0xce39_b7c1_7108_c507,
            0xcb6d_2861_102c_0c25,
        ],
        [
            0xe391_5075_2bce_cdaa,
            0xa496_716e_30fa_3e03,
            0x5c35_e710_0d6d_6ce4,
            0x58d7_614b_24d9_ef51,
        ],
    ),
    affine(
        [
            0xfd76_364e_6739_9e83,
            0x3a58_2139_f42b_1523,
            0x2e4a_c86e_b473_bca5,
            0x3250_fcf6_8663_7c7b,
        ],
        [
            0x15de_24a0_71d4_8c09,
            0x897c_d3c3_3b56_6a82,
            0x97b3_090d_1d7e_b88c,
            0x42e7_c342_667d_3593,
        ],
    ),
    affine(
        [
            0x672e_5730_45ca_7896,
            0x3c0b_c0a5_df64_a4fe,
            0xd28a_3e39_d458_3fa6,
            0x0e91_c723_9c26_40d7,
        ],
        [
            0x1380_4654_3140_ad55,
            0x7e68_8335_75e7_a5ae,
            0x1a22_733b_b8e0_bd6d,
            0x5df6_5c3b_550d_ba22,
        ],
    ),
    affine(
        [
            0x84a4_dc45_f200_d687,
            0x4165_2fc5_b76f_1b24,
            0x85f4_f52d_8c07_fa84,
            0x3a67_e255_4b0c_0bb6,
        ],
        [
            0xa9ed_16b3_02f7_9324,
            0x8c18_8af7_35a7_618a,
            0x26da_f267_163a_fb0d,
            0x27d0_f187_2f1f_cf43,
        ],
    ),
    affine(
        [
            0xf2e2_0117_3b08_83d1,
            0x5763_55bd_683e_54ab,
            0xdeba_2fac_4611_f378,
            0x184f_fa58_19d8_0d51,
        ],
        [
            0x20d2_42c2_6090_6e6f,
            0x45bd_eccc_63f0_4916,
            0xa4c6_d908_26cb_9995,
            0xc0a6_6e27_6688_f359,
        ],
    ),
    affine(
        [
            0xdedd_693d_1c78_4def,
            0xfd8c_d1c6_88b5_8a41,
            0xa7c3_6da0_9085_3b8c,
            0xd6d3_3ade_fa19_5b07,
        ],
        [
            0x550c_1245_93d1_bca6,
            0x09a1_66ab_4b95_eded,
            0x3f78_245f_558a_5dcb,
            0x84aa_ba16_ee19_5d7e,
        ],
    ),
    affine(
        [
            0x3e3f_9aa0_a1b4_5b8b,
            0xfac9_db7d_52a9_5b3e,
            0xa85d_a026_a7ae_9aa0,
            0x301d_9e50_2dc7_e05d,
        ],
        [
            0xd58d_b6ae_a17e_e267,
            0x298d_9ae4_6887_ca61,
            0xe0d2_3c02_6b01_7d72,
            0x6551_b6f6_b306_1223,
        ],
    ),
    affine(
        [
            0x65c1_00f3_cb2c_d793,
            0xa03b_0a53_3aa8_72fd,
            0xfa9a_a25b_89d9_d34e,
            0x9807_d699_fcd8_1356,
        ],
        [
            0x2f6b_f924_7963_4af4,
            0xffe6_30b9_6c58_7853,
            0x86a0_1a4d_1d09_1b2f,
            0xc2a5_9cdc_cab1_1bf2,
        ],
    ),
    affine(
        [
            0xa12d_3890_33bb_291a,
            0x94e8_e1fe_92af_9700,
            0x8ffa_3ad7_326c_48ca,
            0xd58d_4a58_9ed2_7d16,
        ],
        [
            0xa5b0_c9c6_f586_b9d5,
            0x6727_1c16_3b03_4979,
            0x76ea_9263_2dc7_fef6,
            0xd455_14d1_0272_6b85,
        ],
    ),
    affine(
        [
            0x73a9_2894_502b_3348,
            0xe0d2_1379_246b_fd44,
            0xd6b0_9786_11a8_26aa,
            0x419a_6a64_6ddb_817d,
        ],
        [
            0xdb1d_6c81_b092_14b2,
            0x13c6_d072_f3de_e1e2,
            0x545c_9fb1_954c_2fd5,
            0x3325_44cf_1102_f584,
        ],
    ),
    affine(
        [
            0xa0c1_99dd_fb27_76c4,
            0x547b_942d_d2d1_38d4,
            0x4201_4976_a179_046e,
            0x22a6_82f7_c399_6d4d,
        ],
        [
            0x5347_f649_cbaa_285d,
            0x979d_cc31_0265_b068,
            0xb918_c983_5a54_356c,
            0x4f46_06b0_1022_23ee,
        ],
    ),
    affine(
        [
            0x3a7d_e694_995d_2fa2,
            0x6067_c5c3_d417_5a59,
            0x1cf2_58d2_e6cf_e8aa,
            0x67a6_bec2_40de_e065,
        ],
        [
            0x49c2_4ce1_441f_eed5,
            0x1542_c7ee_209a_ca6c,
            0x6c24_9b49_464d_4499,
            0xde69_2b70_22d1_3158,
        ],
    ),
    affine(
        [
            0x7544_dc12_9b82_d28d,
            0x8f4b_c4c6_d009_b30f,
            0xd042_3086_1d8f_4b49,
            0x986a_e250_6f1f_f104,
        ],
        [
            0x2511_0c44_1bb0_7e97,
            0xd86f_c628_9c18_9f25,
            0xe328_a4d9_7d3c_7b61,
            0x003c_ccc0_a646_0e0a,
        ],
    ),
    affine(
        [
            0x79c7_8080_fae0_ba03,
            0x0f5f_609e_dd29_d6d9,
            0x3ecd_0f5d_dff0_672e,
            0xa891_d066_70bd_e99b,
        ],
        [
            0xefc3_edc8_1669_34ae,
            0x1c6b_38f0_feb0_f2cc,
            0x419a_88c4_033c_1ce7,
            0xb596_cd92_2cbf_a1c1,
        ],
    ),
    affine(
        [
            0x51d6_8922_7b1c_0d7c,
            0xdd5b_3158_3e19_066d,
            0x5953_61ea_8307_1bbc,
            0x42c3_15cc_4895_8708,
        ],
        [
            0xd6c4_a72b_b2f9_b1b9,
            0x74f1_a1e1_eb87_f164,
            0x2914_d1df_bb7a_7990,
            0x649a_61ce_571b_9585,
        ],
    ),
    affine(
        [
            0x7d22_8ce6_a567_4455,
            0x28fb_7ea9_758f_d4fd,
            0xbb22_b146_866e_6c05,
            0xf785_b0e0_9806_8875,
        ],
        [
            0xe7bc_490c_10d6_2408,
            0x4b04_b6fd_5f3a_a60a,
            0xe15c_767f_0d9f_5b41,
            0x73fd_b0bf_6080_da6e,
        ],
    ),
    affine(
        [
            0x0443_60f0_018e_22b1,
            0x95f7_eb56_e810_08ff,
            0xaade_e686_3c1d_68bc,
            0x672c_4a51_4d9d_e43e,
        ],
        [
            0x9935_3991_91f3_7104,
            0x1362_4658_9704_d941,
            0x611d_e5a4_ace2_03f7,
            0x548c_7e91_96a2_5bfe,
        ],
    ),
    affine(
        [
            0xf126_ec9f_7449_d036,
            0x982b_1ca7_8de9_b983,
            0x5a47_8022_54b8_8039,
            0x6f01_bd49_c9d9_5245,
        ],
        [
            0x3602_33dd_989e_17db,
            0xa785_51bf_c374_9b08,
            0x11a0_f21a_6087_76ce,
            0x1562_080f_f1d5_deab,
        ],
    ),
    affine(
        [
            0xdec1_dff7_df6e_60a0,
            0xc2a5_95b7_62c1_eada,
            0x7571_a109_fe7f_ea2c,
            0x079d_ba7b_a068_c926,
        ],
        [
            0xfb0d_a5ae_b482_4dea,
            0x83eb_2df3_5751_a397,
            0x1d22_3f9d_2a95_88ab,
            0xdc1e_19b7_43d4_d181,
        ],
    ),
    affine(
        [
            0x8abd_97b1_d0f5_6077,
            0x289d_406e_2d6c_6bd8,
            0x126d_45a8_ea90_7f86,
            0xc116_e30e_bb4d_2865,
        ],
        [
            0x313f_d7fd_a410_c206,
            0x7d5b_d5e8_9e59_c8c5,
            0xb8b1_6d9b_b13b_8765,
            0xe947_8823_c35b_30c2,
        ],
    ),
    affine(
        [
            0xa2b6_ea0e_0faa_4b45,
            0xe509_4111_9e8d_c8ec,
            0x765b_2784_fca9_bdf7,
            0x665f_1a6f_fe0c_6437,
        ],
        [
            0x6e25_a660_2b7f_4ccf,
            0x7ded_e5bf_81e2_15bc,
            0x6e8c_ca29_f7ea_c37f,
            0x490e_2ca4_9ffd_18c2,
        ],
    ),
    affine(
        [
            0x5939_ac38_0d32_af0e,
            0x3e79_10a0_8b72_4fd5,
            0x2d3a_6b3d_8d99_0001,
            0x059c_cb19_edd3_da9a,
        ],
        [
            0x928e_1e3c_97fe_91d1,
            0x1621_f7a3_3956_cecd,
            0xda65_281b_9345_638e,
            0xbb6a_d7ec_cad4_9159,
        ],
    ),
    affine(
        [
            0x32a2_9082_5d8b_dac1,
            0xdf53_c8af_01a7_cd38,
            0x2a1f_28a0_8acc_7d8f,
            0x6a95_01d8_5bf5_dc80,
        ],
        [
            0x30af_f53d_5f1e_f1a3,
            0xf846_1b5c_697a_6f35,
            0x81c6_c6e4_4a3c_56a3,
            0xca64_0ad1_9347_3743,
        ],
    ),
    affine(
        [
            0x11aa_2ec2_54ea_3410,
            0x9c70_46af_cbf3_9f66,
            0x343d_0535_537d_d5e0,
            0x3432_5dcb_458d_8e5b,
        ],
        [
            0x6f3b_1601_f3c8_69c9,
            0x794d_eb3e_ad76_feb8,
            0x96cd_238c_4967_6718,
            0x8568_d1dc_5029_5547,
        ],
    ),
    affine(
        [
            0xd916_cd0b_10a6_483c,
            0xa46a_6529_ce59_6ff8,
            0xeaef_897b_5246_6883,
            0x2d27_033c_b622_fa8c,
        ],
        [
            0x599a_4bf4_edc3_31b2,
            0x2a05_d594_ab14_7bf9,
            0xd012_3f6d_0983_2688,
            0xea17_7493_148e_92a4,
        ],
    ),
    affine(
        [
            0x1db8_2b9f_5c18_74fe,
            0x1bab_3323_6b74_59b2,
            0xe90d_03a2_99cb_5585,
            0x5291_0a01_1565_810b,
        ],
        [
            0xdd2b_2504_ca42_a562,
            0x0549_0ffc_4c59_7233,
            0x511c_2b18_65bc_dfd1,
            0xe3d0_3339_f660_528d,
        ],
    ),
    affine(
        [
            0x8b49_bb9d_9260_e969,
            0x9fae_27b0_bff2_a1da,
            0xaa5d_897c_f601_dc0a,
            0x6e4b_2057_4af2_9f6a,
        ],
        [
            0xc0ac_3c58_afa1_6213,
            0x3e93_7c54_efd0_4659,
            0x46d7_eaad_0896_b1d2,
            0x61d4_96ee_a86c_4f26,
        ],
    ),
    affine(
        [
            0x3692_0e63_cc49_40cd,
            0xd62b_953b_ef29_4a13,
            0x4457_d51d_bb46_a198,
            0x392c_4bba_3e61_0624,
        ],
        [
            0x5fde_d582_8714_6bd2,
            0xfcfd_8679_5688_2209,
            0xb3c3_d7bf_6b59_4c91,
            0xe50c_821a_d6af_849d,
        ],
    ),
    affine(
        [
            0x6cd5_ed29_e021_934b,
            0x61a0_43cd_71bb_d4fc,
            0x3e1c_d4ee_d443_2405,
            0x8d43_5a0f_dd81_431f,
        ],
        [
            0x968f_1cec_eaa1_d1ac,
            0x08f9_ce94_75fe_eb9b,
            0x5329_12cb_2a67_1076,
            0xbcd8_4336_81b3_2c85,
        ],
    ),
    affine(
        [
            0x17d8_7134_0893_be7b,
            0xf4ef_e021_b380_29c0,
            0x1a9d_18eb_72d5_c720,
            0x5821_b002_dba2_7725,
        ],
        [
            0x1bbe_9540_e59f_2363,
            0x869c_04f1_25de_d1c3,
            0xdf9b_62f6_3fff_5866,
            0x23ec_12d6_7a53_8534,
        ],
    ),
    affine(
        [
            0xd4db_c74d_f022_2957,
            0x6242_89e1_dcb5_8b8b,
            0x121e_f296_d3ae_a625,
            0xdbd2_f3d3_4bee_bf77,
        ],
        [
            0x3e34_4b3b_3838_fb9f,
            0x587e_5213_3edb_809e,
            0xeb3e_890a_bc26_ed34,
            0x94a1_6bbe_7e57_62d0,
        ],
    ),
    affine(
        [
            0x2cdc_f0c2_a8a3_b072,
            0x1e2a_1b96_700b_b9b1,
            0x8464_c309_3dc7_2e91,
            0xd829_ab2d_2eed_358c,
        ],
        [
            0xcf3b_c0b0_b543_775e,
            0x1662_73e2_d406_aaf7,
            0xe1f6_c7be_2a59_8059,
            0x3ec1_bbe4_59ca_e899,
        ],
    ),
    affine(
        [
            0x28b9_45c8_67e0_45e8,
            0x631e_6edd_fe1a_a0bd,
            0x61e3_fe02_8563_0a57,
            0x8ff0_1da6_82fd_da57,
        ],
        [
            0x5e03_9b1b_1b7d_52d8,
            0x7256_5cec_7b0f_557f,
            0x6452_91e2_e580_38b4,
            0x3be3_b91e_f709_bc92,
        ],
    ),
    affine(
        [
            0x1f97_fea1_c9f6_4e8b,
            0xa942_f1f9_5dab_9175,
            0x3fbe_a9cf_65bd_d242,
            0x84d0_6719_1caf_fc0e,
        ],
        [
            0xc46f_bcd4_b309_00d9,
            0x6130_4a7c_351e_f683,
            0xc68b_fd91_caf3_f8b3,
            0xd8c9_d818_f5b6_ea38,
        ],
    ),
    affine(
        [
            0x672f_c426_8893_34fc,
            0x9433_543b_9d29_6f1c,
            0xf49d_996f_aee4_8687,
            0xd2b3_ef86_3cbf_f9c5,
        ],
        [
            0xd451_1c8e_8e2f_4f0e,
            0x921b_a797_f1b1_baeb,
            0x5b04_6629_035c_f83c,
            0x566d_7e00_1025_a8ee,
        ],
    ),
    affine(
        [
            0xc96a_4975_1f46_1042,
            0x21b5_fa95_141f_580f,
            0x3e70_b728_e31a_34fa,
            0xfc8b_9e62_fd84_b49a,
        ],
        [
            0xf51d_b652_4f3d_820d,
            0x6da7_7b7c_5a01_4ab0,
            0x8bfc_86cb_0b63_b608,
            0xd5b4_287a_2a58_16f7,
        ],
    ),
    affine(
        [
            0x89c4_cc1d_3877_38ca,
            0xf240_907e_bc70_7101,
            0x30c6_1943_6dd3_f71e,
            0x07a1_e7e2_c7de_6ba1,
        ],
        [
            0x41a8_d771_4d3c_7049,
            0x0312_3fe1_58e4_5dd2,
            0xb282_8204_cb47_806d,
            0x9cfc_4945_aa3f_d5ff,
        ],
    ),
    affine(
        [
            0x291d_9c0a_b90a_4a9d,
            0xe55a_cd83_3679_e294,
            0x4149_94e1_dc29_a3c6,
            0xd73f_c630_0614_a355,
        ],
        [
            0x31dd_9411_78e8_3eb1,
            0xc0d4_3d80_00c8_8792,
            0xb1b7_1c30_ce01_e631,
            0x03ed_6f0e_2cd6_9c0d,
        ],
    ),
    affine(
        [
            0x8aa1_7c95_7d46_2774,
            0xedf5_380b_dd43_88c8,
            0x29f9_e1eb_a1a2_b0c0,
            0xdabd_6202_9b4d_0d13,
        ],
        [
            0xed0c_c412_a77e_a93f,
            0xcc26_3496_d577_e42e,
            0x31cb_9889_6542_4681,
            0x9ac7_84cd_c8ad_3fcd,
        ],
    ),
    affine(
        [
            0xbf19_49e6_34bf_9a19,
            0xb067_b13c_d17f_e6d3,
            0xb6bd_8a41_6b9f_aa62,
            0x2066_8209_7145_47d0,
        ],
        [
            0x076a_4965_a9d1_fd83,
            0xa1fd_67f8_aa68_2fbd,
            0xde57_38a8_930d_e06d,
            0x113c_a8c8_0168_fe5d,
        ],
    ),
    affine(
        [
            0x8a0e_8317_4c8c_609c,
            0x4968_8dc9_11e3_a74c,
            0x1ad0_857e_7e1d_bcc7,
            0x2150_8b35_b4af_e0f0,
        ],
        [
            0x9408_df41_40f7_fcb5,
            0x8ccd_53fc_446f_e12d,
            0x8368_1e41_4ad6_4ae9,
            0xe2f8_f5d3_f58b_e2cd,
        ],
    ),
    affine(
        [
            0x76ae_0b0e_7498_33af,
            0xb17a_d259_fbe7_17c2,
            0x85b3_bf94_c726_9ad1,
            0xcfc7_4658_9e4a_1407,
        ],
        [
            0x11e7_bb19_3097_8ef8,
            0xe8a1_006a_ef0e_41f6,
            0xbe4f_9367_e271_322c,
            0x9ee2_5d02_0b5b_e979,
        ],
    ),
    affine(
        [
            0x7f3f_b1c1_fc2a_abf6,
            0xf379_9871_31d5_ed29,
            0x6033_c611_4f72_32d6,
            0x99f8_88ff_112b_3f5d,
        ],
        [
            0xfc98_3789_dfce_6f67,
            0xe4bf_a2b0_706a_c282,
            0x4f35_31d9_3f8b_3a2d,
            0x5d6c_b143_8027_1b23,
        ],
    ),
    affine(
        [
            0x496b_bc61_62ab_6cc2,
            0xfff5_9bdc_9abb_c3aa,
            0x70a8_313e_6db1_fe12,
            0xd4cf_299b_5290_4a67,
        ],
        [
            0xf934_6544_e517_69f9,
            0xffed_4546_c22d_751e,
            0xe4d8_a113_5f29_2428,
            0xfc49_4ce7_a52a_4c83,
        ],
    ),
    affine(
        [
            0xd4ea_99cf_e649_ce7f,
            0xd897_e7a5_fc7d_75bb,
            0xe77a_915d_28de_dac2,
            0xf9c1_c90b_9aac_1fc3,
        ],
        [
            0xab11_3c2d_fa54_a06b,
            0x144b_ec23_5d38_d3dc,
            0x4242_9ee2_ef2f_1a7f,
            0x7c7d_eb67_a844_cd38,
        ],
    ),
    affine(
        [
            0x0432_1912_3958_5f43,
            0x5700_d21e_b9a1_7624,
            0x7239_9f89_9019_993b,
            0x0594_9c04_0725_7fa1,
        ],
        [
            0x0740_1e7b_f723_3606,
            0x9bf0_d4e8_dc71_f1d9,
            0x45df_f173_12db_1759,
            0xbdf1_d7ea_1dc3_9756,
        ],
    ),
    affine(
        [
            0xcad2_cccd_b85b_089e,
            0x6233_002b_e806_3cb1,
            0x0fe2_c0ae_1093_724f,
            0x3fc4_2406_7a1f_679b,
        ],
        [
            0x66aa_aef8_c662_9ecf,
            0xcf9f_c800_f793_4c94,
            0x2aed_bb47_eda9_8d26,
            0x5bb2_4300_9e58_1be5,
        ],
    ),
    affine(
        [
            0xa73c_1a30_04d8_5e13,
            0x8e41_00d7_f5b4_bfe1,
            0x467d_26bf_88c1_3fd7,
            0x95e3_476b_96a9_454d,
        ],
        [
            0x9bfd_92a1_32b7_bcca,
            0x4043_f9d4_c830_228e,
            0xa88d_cbf9_f340_e0ec,
            0x4676_645e_a10f_7550,
        ],
    ),
    affine(
        [
            0xf4bc_4671_406b_50e4,
            0x03cb_b8d5_2209_b18d,
            0x8f6e_6637_ecb6_7bba,
            0x49ef_a5f0_a397_8fe3,
        ],
        [
            0xb721_0c6a_6dee_f872,
            0x0bd2_e06a_cb55_5371,
            0x9148_ff2b_ac15_3b35,
            0x8551_c536_05e9_3452,
        ],
    ),
    affine(
        [
            0xa697_ef31_3de1_6f2d,
            0x7285_0383_b2b9_1283,
            0x45bd_7720_0497_c5b0,
            0xf9d9_f00c_0c3d_1048,
        ],
        [
            0x85f8_e9d1_a4c3_4e09,
            0x4d99_ef6d_b92b_6cba,
            0x473f_886a_537b_8fcd,
            0x0dde_e1f4_0415_4e79,
        ],
    ),
    affine(
        [
            0xd19c_9b1d_4d5a_20c5,
            0x41af_2eae_2ba4_b223,
            0x59f3_3217_266f_a0af,
            0x050f_1973_f020_4768,
        ],
        [
            0xb02b_3a10_92e1_6df0,
            0x13d0_e0a9_b6b5_40ae,
            0xd1fe_a9a5_a272_feaf,
            0xe3a7_23ef_8d64_df2a,
        ],
    ),
    affine(
        [
            0xada7_e963_00cb_7a69,
            0xbec0_4e4d_b26c_d86e,
            0xd9aa_4cfc_8af6_741b,
            0xe78e_6b2a_ff0e_7073,
        ],
        [
            0x3b68_ea73_3116_38c8,
            0xc304_2b42_b049_6b7d,
            0x9e36_a299_adda_eea8,
            0x1444_2eb0_e6c8_7bde,
        ],
    ),
    affine(
        [
            0x7c2b_237b_e99a_ac39,
            0x19e7_c3f9_b002_4f02,
            0xdd84_7472_97fe_c477,
            0x811a_6c2b_d2a5_47d0,
        ],
        [
            0xa12a_a0c4_d083_ff64,
            0x058c_ec6f_1836_8f72,
            0x1524_a0f5_ea4b_fed6,
            0xa923_0acb_d163_d0cb,
        ],
    ),
    affine(
        [
            0xec9b_2d37_3224_8956,
            0xe827_db6e_ec05_db6d,
            0xd83b_1b49_7c15_38c6,
            0x8ac7_e1b9_4ed3_85de,
        ],
        [
            0x0175_4c4a_adb1_e63c,
            0x6444_f1bf_c897_43d8,
            0x7067_cfd8_e244_8a48,
            0x2bc1_5c27_3913_ccb5,
        ],
    ),
    affine(
        [
            0x67ce_bdfa_c42d_623c,
            0xa8d4_eb58_c6aa_ad35,
            0xd2a5_d0a7_65f1_6013,
            0x534d_45db_6bac_a8e2,
        ],
        [
            0x17fd_f664_419e_500c,
            0xeef0_93e0_f23a_631d,
            0x4154_357f_992c_cec8,
            0xfad6_69c8_9a2a_54e4,
        ],
    ),
];

#[cfg(target_arch = "riscv64")]
const fn word(slot: u32, inverse: bool) -> u32 {
    let index = 2 * slot + inverse as u32;
    ((0x62 + index / 8) << 25) | ((index % 8) << 12) | 0x0b
}

#[cfg(not(target_arch = "riscv64"))]
fn modulus(slot: u32) -> alloy_primitives::U256 {
    match slot {
        BASE => alloy_primitives::U256::from_limbs(P.0),
        ORDER => alloy_primitives::U256::from_limbs(N.0),
        _ => unreachable!("P-256 uses only Xbigint slots 2 and 3"),
    }
}

#[inline(always)]
fn mulmod_out<'a, const SLOT: u32>(
    a: &U256,
    b: &U256,
    out: &'a mut MaybeUninit<U256>,
) -> &'a mut U256 {
    #[cfg(target_arch = "riscv64")]
    // SAFETY: Xbigint reads two live 8-byte-aligned operands and writes all four output limbs.
    unsafe {
        asm!(
            ".word {word}",
            word = const word(SLOT, false),
            in("a0") a,
            in("a1") b,
            in("a2") out.as_mut_ptr(),
            options(nostack),
        );
        out.assume_init_mut()
    }
    #[cfg(not(target_arch = "riscv64"))]
    {
        let prod = alloy_primitives::U256::from_limbs(a.0)
            .mul_mod(alloy_primitives::U256::from_limbs(b.0), modulus(SLOT));
        out.write(U256(*prod.as_limbs()))
    }
}

/// Callers must exclude zero: Xbigint `INVMOD` aborts the trace on a zero divisor.
#[inline(always)]
fn invmod_out<'a, const SLOT: u32>(value: &U256, out: &'a mut MaybeUninit<U256>) -> &'a mut U256 {
    debug_assert!(!value.is_zero());
    #[cfg(target_arch = "riscv64")]
    // SAFETY: Xbigint reads one nonzero 8-byte-aligned operand and writes all four output limbs.
    unsafe {
        asm!(
            ".word {word}",
            word = const word(SLOT, true),
            in("a0") value,
            in("a1") out.as_mut_ptr(),
            options(nostack),
        );
        out.assume_init_mut()
    }
    #[cfg(not(target_arch = "riscv64"))]
    {
        let inv = alloy_primitives::U256::from_limbs(value.0)
            .inv_mod(modulus(SLOT))
            .expect("nonzero prime-field element");
        out.write(U256(*inv.as_limbs()))
    }
}

#[inline(always)]
fn lt(a: &U256, b: &U256) -> bool {
    if a.0[3] != b.0[3] {
        return a.0[3] < b.0[3];
    }
    if a.0[2] != b.0[2] {
        return a.0[2] < b.0[2];
    }
    if a.0[1] != b.0[1] {
        return a.0[1] < b.0[1];
    }
    a.0[0] < b.0[0]
}

#[inline(always)]
fn sub4(a: [u64; 4], b: [u64; 4]) -> ([u64; 4], bool) {
    let (d0, b0) = a[0].overflowing_sub(b[0]);
    let (d1, b1a) = a[1].overflowing_sub(b[1]);
    let (d1, b1b) = d1.overflowing_sub(u64::from(b0));
    let (d2, b2a) = a[2].overflowing_sub(b[2]);
    let (d2, b2b) = d2.overflowing_sub(u64::from(b1a | b1b));
    let (d3, b3a) = a[3].overflowing_sub(b[3]);
    let (d3, b3b) = d3.overflowing_sub(u64::from(b2a | b2b));
    ([d0, d1, d2, d3], b3a | b3b)
}

#[cfg(target_arch = "riscv64")]
#[inline(always)]
fn sub_p_limbs(a: [u64; 4], b: [u64; 4], p1: u64, p3: u64) -> [u64; 4] {
    let (mut r0, mut r1, mut r2, mut r3) = (a[0], a[1], a[2], a[3]);
    // SAFETY: pure register arithmetic computing `(a - b) mod P` for `a, b < P`.
    // When `a < b`, adds `P = [-1, p1, 0, p3]` with `p1 = P[1]` and `p3 = P[3]` hoisted by callers.
    unsafe {
        asm!(
            "sltu {c},  {r0}, {b0}",
            "sub  {r0}, {r0}, {b0}",
            "sltu {t},  {r1}, {b1}",
            "sub  {r1}, {r1}, {b1}",
            "sltu {u},  {r1}, {c}",
            "sub  {r1}, {r1}, {c}",
            "or   {c},  {t},  {u}",
            "sltu {t},  {r2}, {b2}",
            "sub  {r2}, {r2}, {b2}",
            "sltu {u},  {r2}, {c}",
            "sub  {r2}, {r2}, {c}",
            "or   {c},  {t},  {u}",
            "sltu {t},  {r3}, {b3}",
            "sub  {r3}, {r3}, {b3}",
            "sltu {u},  {r3}, {c}",
            "sub  {r3}, {r3}, {c}",
            "or   {c},  {t},  {u}",
            "beqz {c},  1f",
            "snez {c},  {r0}",
            "addi {r0}, {r0}, -1",
            "add  {u},  {p1}, {c}",
            "add  {r1}, {r1}, {u}",
            "sltu {c},  {r1}, {u}",
            "add  {r2}, {r2}, {c}",
            "sltu {c},  {r2}, {c}",
            "add  {r3}, {r3}, {p3}",
            "add  {r3}, {r3}, {c}",
            "1:",
            r0 = inout(reg) r0,
            r1 = inout(reg) r1,
            r2 = inout(reg) r2,
            r3 = inout(reg) r3,
            b0 = in(reg) b[0],
            b1 = in(reg) b[1],
            b2 = in(reg) b[2],
            b3 = in(reg) b[3],
            p1 = in(reg) p1,
            p3 = in(reg) p3,
            c = out(reg) _,
            t = out(reg) _,
            u = out(reg) _,
            options(pure, nomem, nostack),
        );
    }
    [r0, r1, r2, r3]
}

#[cfg(not(target_arch = "riscv64"))]
#[inline(always)]
fn sub_p_limbs(a: [u64; 4], b: [u64; 4], p1: u64, p3: u64) -> [u64; 4] {
    let (diff, borrow) = sub4(a, b);
    if !borrow {
        return diff;
    }
    let (r0, c0) = diff[0].overflowing_add(P.0[0]);
    let (r1, c1a) = diff[1].overflowing_add(p1);
    let (r1, c1b) = r1.overflowing_add(u64::from(c0));
    let (r2, c2) = diff[2].overflowing_add(u64::from(c1a | c1b));
    let r3 = diff[3].wrapping_add(p3).wrapping_add(u64::from(c2));
    [r0, r1, r2, r3]
}

#[inline(always)]
fn sub_p(a: &U256, b: &U256) -> U256 {
    U256(sub_p_limbs(a.0, b.0, P.0[1], P.0[3]))
}

#[inline(always)]
fn sub_p_with(a: &U256, b: &U256, p1: u64, p3: u64) -> U256 {
    U256(sub_p_limbs(a.0, b.0, p1, p3))
}

#[cold]
#[inline(always)]
fn sub_1_borrow(x: &mut U256) {
    if (x.0[1] | x.0[2] | x.0[3]) == 0 {
        *x = P_MINUS_1;
        return;
    }
    x.0[0] = u64::MAX;
    if x.0[1] != 0 {
        x.0[1] -= 1;
    } else {
        x.0[1] = u64::MAX;
        if x.0[2] != 0 {
            x.0[2] -= 1;
        } else {
            x.0[2] = u64::MAX;
            x.0[3] -= 1;
        }
    }
}

/// Computes `(*x - 1) mod P` in place for canonical `*x < P`.
#[inline(always)]
fn sub_1_in_place(x: &mut U256) {
    if x.0[0] != 0 {
        x.0[0] -= 1;
    } else {
        sub_1_borrow(x);
    }
}

/// Replaces `p` by `2^count·p` using slope `(3/2)·(x² − 1)·y⁻¹`.
/// P-256 has odd prime order `N`, so every finite curve point has `y != 0`.
#[inline(never)]
fn double_n(p: &mut Affine, count: usize) {
    let p1 = P.0[1];
    let p3 = P.0[3];
    let mut s0 = MaybeUninit::uninit();
    let mut s1 = MaybeUninit::uninit();
    let mut slope_slot = MaybeUninit::uninit();
    let mut slope2_slot = MaybeUninit::uninit();
    for _ in 0..count {
        let xx = mulmod_out::<BASE>(&p.x, &p.x, &mut s0);
        sub_1_in_place(xx);
        let numerator = mulmod_out::<BASE>(xx, &THREE_HALVES, &mut s1);
        let y_inv = invmod_out::<BASE>(&p.y, &mut s0);
        let slope = mulmod_out::<BASE>(numerator, y_inv, &mut slope_slot);
        let slope2 = mulmod_out::<BASE>(slope, slope, &mut slope2_slot);
        let two_x = mulmod_out::<BASE>(&p.x, &TWO, &mut s1);
        let x3 = sub_p_limbs(slope2.0, two_x.0, p1, p3);
        let dx = U256(sub_p_limbs(p.x.0, x3, p1, p3));
        p.x = U256(x3);
        let prod = mulmod_out::<BASE>(slope, &dx, &mut s0);
        p.y = U256(sub_p_limbs(prod.0, p.y.0, p1, p3));
    }
}

#[cold]
#[inline(never)]
fn add_same_x(p: &mut Affine, y: &U256) -> bool {
    if *y == p.y {
        double_n(p, 1);
        true
    } else {
        false
    }
}

/// Replaces `p` by `p + (x, y)` and returns `false` when the sum is infinity.
#[inline(never)]
fn add_assign(p: &mut Affine, x: &U256, y: &U256) -> bool {
    let p1 = P.0[1];
    let p3 = P.0[3];
    let dx = sub_p_with(x, &p.x, p1, p3);
    if dx.is_zero() {
        return add_same_x(p, y);
    }
    let mut s0 = MaybeUninit::uninit();
    let mut s1 = MaybeUninit::uninit();
    let mut slope_slot = MaybeUninit::uninit();
    let dx_inv = invmod_out::<BASE>(&dx, &mut s0);
    let dy = sub_p_with(y, &p.y, p1, p3);
    let slope = mulmod_out::<BASE>(&dy, dx_inv, &mut slope_slot);
    let slope2 = mulmod_out::<BASE>(slope, slope, &mut s0);
    let t = sub_p_with(slope2, &p.x, p1, p3);
    let x3 = sub_p_with(&t, x, p1, p3);
    let diff = sub_p_with(&p.x, &x3, p1, p3);
    p.x = x3;
    let prod = mulmod_out::<BASE>(slope, &diff, &mut s1);
    p.y = sub_p_with(prod, &p.y, p1, p3);
    true
}

/// Fills `out` with `(2i + 1)·q` for `i < Q_TABLE`. Since P-256 has prime order
/// `N > 15`, every multiple is finite and distinct.
fn fill_odd_multiples<'a>(
    q: &Affine,
    out: &'a mut [MaybeUninit<Affine>; Q_TABLE],
) -> &'a [Affine; Q_TABLE] {
    let mut twice = *q;
    double_n(&mut twice, 1);
    let mut cur = *q;
    out[0].write(cur);
    for slot in &mut out[1..] {
        add_assign(&mut cur, &twice.x, &twice.y);
        slot.write(cur);
    }
    // SAFETY: `out[0]` and every element in `out[1..Q_TABLE]` was initialized above.
    unsafe { &*out.as_ptr().cast::<[Affine; Q_TABLE]>() }
}

/// Writes the nonzero width-`W` NAF (`2 <= W <= 15`) terms of 256-bit `k` in ascending bit
/// order into `out` and returns the initialized prefix.
fn wnaf_sparse<'a, const W: usize>(k: &U256, out: &'a mut [MaybeUninit<NafTerm>]) -> &'a [NafTerm] {
    let half = 1i32 << (W - 1);
    let full = 1i32 << W;
    let mask = (full - 1) as u64;
    let [k0, k1, k2, k3] = k.0;
    let mut bit = 0usize;
    let mut carry = 0i32;
    let mut len = 0usize;
    while bit < DIGITS {
        let limb = bit >> 6;
        let shift = bit & 63;
        let cur_word = match limb {
            0 => k0 >> shift,
            1 => k1 >> shift,
            2 => k2 >> shift,
            3 => k3 >> shift,
            _ => 0,
        };
        if (cur_word & 1) as i32 == carry {
            bit += 1;
            continue;
        }
        let combined = if shift + W > 64 && limb < 3 {
            let next_word = match limb {
                0 => k1,
                1 => k2,
                _ => k3,
            };
            cur_word | (next_word << (64 - shift))
        } else {
            cur_word
        };
        let mut digit = (combined & mask) as i32 + carry;
        if digit >= half {
            digit -= full;
            carry = 1;
        } else {
            carry = 0;
        }
        out[len].write(NafTerm {
            bit: bit as u16,
            digit: digit as i16,
        });
        len += 1;
        bit += W;
    }
    // SAFETY: `out[..len]` was initialized in the loop above.
    unsafe { core::slice::from_raw_parts(out.as_ptr().cast::<NafTerm>(), len) }
}

/// Computes `u1·G + u2·q` and returns the resulting affine x-coordinate, or `None` for infinity.
fn linear_combination_x(u1: &U256, u2: &U256, q: &Affine) -> Option<U256> {
    let mut q_buf = [MaybeUninit::uninit(); Q_TABLE];
    let q_odd = fill_odd_multiples(q, &mut q_buf);
    let mut g_buf = [MaybeUninit::uninit(); G_MAX_TERMS];
    let mut q_tbuf = [MaybeUninit::uninit(); Q_MAX_TERMS];
    let g_terms = wnaf_sparse::<W_G>(u1, &mut g_buf);
    let q_terms = wnaf_sparse::<W_Q>(u2, &mut q_tbuf);

    let mut gi = g_terms.len();
    let mut qi = q_terms.len();
    let mut acc = Affine { x: ZERO, y: ZERO };
    let mut finite = false;
    let mut cur_bit = 0usize;
    let mut neg_y = MaybeUninit::uninit();

    while gi > 0 || qi > 0 {
        let g_bit = if gi > 0 {
            usize::from(g_terms[gi - 1].bit)
        } else {
            0
        };
        let q_bit = if qi > 0 {
            usize::from(q_terms[qi - 1].bit)
        } else {
            0
        };
        let next_bit = if gi > 0 && (qi == 0 || g_bit >= q_bit) {
            g_bit
        } else {
            q_bit
        };

        if finite {
            double_n(&mut acc, cur_bit - next_bit);
        }
        cur_bit = next_bit;

        if gi > 0 && g_bit == next_bit {
            gi -= 1;
            let dg = g_terms[gi].digit;
            let pt = &G_ODD[((dg.unsigned_abs() as usize) >> 1) & (G_TABLE - 1)];
            let y: &U256 = if dg < 0 {
                mulmod_out::<BASE>(&pt.y, &P_MINUS_1, &mut neg_y)
            } else {
                &pt.y
            };
            if finite {
                finite = add_assign(&mut acc, &pt.x, y);
            } else {
                acc = Affine { x: pt.x, y: *y };
                finite = true;
            }
        }
        if qi > 0 && q_bit == next_bit {
            qi -= 1;
            let dq = q_terms[qi].digit;
            let pt = &q_odd[((dq.unsigned_abs() as usize) >> 1) & (Q_TABLE - 1)];
            let y: &U256 = if dq < 0 {
                mulmod_out::<BASE>(&pt.y, &P_MINUS_1, &mut neg_y)
            } else {
                &pt.y
            };
            if finite {
                finite = add_assign(&mut acc, &pt.x, y);
            } else {
                acc = Affine { x: pt.x, y: *y };
                finite = true;
            }
        }
    }
    if finite && cur_bit > 0 {
        double_n(&mut acc, cur_bit);
    }
    finite.then_some(acc.x)
}

#[inline]
fn read_be_word(bytes: &[u8]) -> U256 {
    let chunks = bytes.as_chunks::<8>().0;
    U256([
        u64::from_be_bytes(chunks[3]),
        u64::from_be_bytes(chunks[2]),
        u64::from_be_bytes(chunks[1]),
        u64::from_be_bytes(chunks[0]),
    ])
}

fn parse_pubkey(bytes: &[u8; 64]) -> Option<Affine> {
    let x = read_be_word(&bytes[..32]);
    let y = read_be_word(&bytes[32..]);
    if !lt(&x, &P) || !lt(&y, &P) {
        return None;
    }
    // P-256 has cofactor one; the curve equation `y² = x³ − 3x + b` rejects `(0, 0)`
    // and suffices for subgroup membership.
    let mut s0 = MaybeUninit::uninit();
    let mut s1 = MaybeUninit::uninit();
    let x2 = mulmod_out::<BASE>(&x, &x, &mut s0);
    let x3 = mulmod_out::<BASE>(x2, &x, &mut s1);
    let three_x = mulmod_out::<BASE>(&x, &THREE, &mut s0);
    let rhs = sub_p(&sub_p(x3, three_x), &NEG_B);
    let y2 = mulmod_out::<BASE>(&y, &y, &mut s0);
    (*y2 == rhs).then_some(Affine { x, y })
}

pub(crate) fn verify_signature(msg: &[u8; 32], sig: &[u8; 64], pk: &[u8; 64]) -> bool {
    let r = read_be_word(&sig[..32]);
    let s = read_be_word(&sig[32..]);
    if r.is_zero() || !lt(&r, &N) || s.is_zero() || !lt(&s, &N) {
        return false;
    }
    let Some(q) = parse_pubkey(pk) else {
        return false;
    };

    // Either half of the scalar range is valid for s. MULMOD also reduces
    // the 256-bit message integer, which may exceed the group order.
    let mut s0 = MaybeUninit::uninit();
    let mut s1 = MaybeUninit::uninit();
    let mut s2 = MaybeUninit::uninit();
    let s_inv = invmod_out::<ORDER>(&s, &mut s0);
    let z = read_be_word(msg);
    let u1 = mulmod_out::<ORDER>(&z, s_inv, &mut s1);
    let u2 = mulmod_out::<ORDER>(&r, s_inv, &mut s2);
    let Some(x) = linear_combination_x(u1, u2, &q) else {
        return false;
    };
    // Compare r to x mod n. Since p < 2n, one subtraction suffices.
    let reduced_x = if lt(&x, &N) {
        x
    } else {
        U256(sub4(x.0, N.0).0)
    };
    r == reduced_x
}

#[cfg(test)]
mod tests;
