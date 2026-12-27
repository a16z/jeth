//! Precomputed affine Miller-loop line coefficients for the BN254 G2 generator.
//!
//! Checked against runtime `prepare_g2(G2_GENERATOR)` in `pairing::tests`.

use super::fq::U256;
use super::pairing::{EllCoeff, Fq2, NUM_LINES};

#[rustfmt::skip]
pub(super) const X_BYTES: [u8; 64] = [
    0x19, 0x8e, 0x93, 0x93, 0x92, 0x0d, 0x48, 0x3a,
    0x72, 0x60, 0xbf, 0xb7, 0x31, 0xfb, 0x5d, 0x25,
    0xf1, 0xaa, 0x49, 0x33, 0x35, 0xa9, 0xe7, 0x12,
    0x97, 0xe4, 0x85, 0xb7, 0xae, 0xf3, 0x12, 0xc2,
    0x18, 0x00, 0xde, 0xef, 0x12, 0x1f, 0x1e, 0x76,
    0x42, 0x6a, 0x00, 0x66, 0x5e, 0x5c, 0x44, 0x79,
    0x67, 0x43, 0x22, 0xd4, 0xf7, 0x5e, 0xda, 0xdd,
    0x46, 0xde, 0xbd, 0x5c, 0xd9, 0x92, 0xf6, 0xed,
];

#[rustfmt::skip]
pub(super) const Y_BYTES: [u8; 64] = [
    0x09, 0x06, 0x89, 0xd0, 0x58, 0x5f, 0xf0, 0x75,
    0xec, 0x9e, 0x99, 0xad, 0x69, 0x0c, 0x33, 0x95,
    0xbc, 0x4b, 0x31, 0x33, 0x70, 0xb3, 0x8e, 0xf3,
    0x55, 0xac, 0xda, 0xdc, 0xd1, 0x22, 0x97, 0x5b,
    0x12, 0xc8, 0x5e, 0xa5, 0xdb, 0x8c, 0x6d, 0xeb,
    0x4a, 0xab, 0x71, 0x80, 0x8d, 0xcb, 0x40, 0x8f,
    0xe3, 0xd1, 0xe7, 0x69, 0x0c, 0x43, 0xd3, 0x7b,
    0x4c, 0xe6, 0xcc, 0x01, 0x66, 0xfa, 0x7d, 0xaa,
];

#[rustfmt::skip]
pub(super) const NEG_Y_BYTES: [u8; 64] = [
    0x27, 0x5d, 0xc4, 0xa2, 0x88, 0xd1, 0xaf, 0xb3,
    0xcb, 0xb1, 0xac, 0x09, 0x18, 0x75, 0x24, 0xc7,
    0xdb, 0x36, 0x39, 0x5d, 0xf7, 0xbe, 0x3b, 0x99,
    0xe6, 0x73, 0xb1, 0x3a, 0x07, 0x5a, 0x65, 0xec,
    0x1d, 0x9b, 0xef, 0xcd, 0x05, 0xa5, 0x32, 0x3e,
    0x6d, 0xa4, 0xd4, 0x35, 0xf3, 0xb6, 0x17, 0xcd,
    0xb3, 0xaf, 0x83, 0x28, 0x5c, 0x2d, 0xf7, 0x11,
    0xef, 0x39, 0xc0, 0x15, 0x71, 0x82, 0x7f, 0x9d,
];

#[rustfmt::skip]
pub(super) const COEFFS: [EllCoeff; NUM_LINES] = [
    EllCoeff {
        lam: Fq2 { c0: U256([0x094edcbfa224d3d5, 0x193b54e64d347301, 0x98005e68cacde68a, 0x237db2935c4432bc]), c1: U256([0xfba44e801d415637, 0xfafa05dd6b4ba735, 0x707c3ec1809ae9ba, 0x124077e14a7d826a]) },
        mu: Fq2 { c0: U256([0xd6e067932b6a7e0d, 0x8fbce03349a8dc1d, 0x7676d0000961488f, 0x03b7178c857630da]), c1: U256([0xefe1e96b86397652, 0x6f0bf9cd98c81278, 0xe3520b9dfa601ead, 0x2b17c2b12c26fdd0]) },
    },
    EllCoeff {
        lam: Fq2 { c0: U256([0x52a7ed0c533b7173, 0x4853249bb5ee22ba, 0xbfa13123614ecf9c, 0x06567a7f6972b7bb]), c1: U256([0xac76a450359f819e, 0x3eaf32c7cf422f26, 0xc42d7517ae6f5945, 0x0899cb1e339f7582]) },
        mu: Fq2 { c0: U256([0x42d688d7afd9cd67, 0xdfa95eda9f287f48, 0x30af75417670de33, 0x1121d4ca1c2cab36]), c1: U256([0x7110f2c9a228f7d8, 0x4b347bfe7c4c55c2, 0x8f14f6c3a2e2c9d7, 0x083ef274ba7913a5]) },
    },
    EllCoeff {
        lam: Fq2 { c0: U256([0xd089e9cfdefb1db8, 0xb4254476fc23a674, 0x9ddfd61d289b65a9, 0x1e2f561324ef4447]), c1: U256([0x31f6975b220642ea, 0x4d1ed330f67a6a9e, 0xccd852893796296e, 0x0094ff1987d19b62]) },
        mu: Fq2 { c0: U256([0xca59996d24cc1947, 0x53f386e8360c2a5a, 0x66c2d7d0d176a3bc, 0x2cfcc62a17fbeecb]), c1: U256([0x9dd9a9e34168d8a9, 0x35cbda0f2ddc7338, 0xae9afc57944748b8, 0x12f0a1f8cf564067]) },
    },
    EllCoeff {
        lam: Fq2 { c0: U256([0x50fecbfc3168e38b, 0x3073c35ba67a07e5, 0xb0d9366e58d0ef69, 0x21bd26686de101cc]), c1: U256([0x123f22beb856fd4c, 0x2b19ccacf616c4c6, 0x6c061bf10ca87f27, 0x16e9c4f4fa600e3b]) },
        mu: Fq2 { c0: U256([0x5193ae7f082f4877, 0xf18b88491baca561, 0x1a43c30367cea6b6, 0x2b9fe877b8c6d00f]), c1: U256([0x21137628c67d0ad2, 0xfd963a9f2b093c05, 0xd87c802d9975ff63, 0x104d48f47b73fea4]) },
    },
    EllCoeff {
        lam: Fq2 { c0: U256([0x50ec428021335c8b, 0x8f1fef127f67f5f3, 0x3b1e9fe6ae4a9712, 0x12077456721c7b44]), c1: U256([0x994de7b13d62b309, 0xdbb2dade2fad7eff, 0xb4b50a4944dd38b2, 0x0fd865aa8f8e82cd]) },
        mu: Fq2 { c0: U256([0xc1ea7805847b53cb, 0x8004e24f48ae8888, 0x48959fba3501ba6b, 0x0b1d3a09879c8647]), c1: U256([0x3837f4944b4242fd, 0x2fc4fdd28634d8bb, 0x1fd34c0da9eb1547, 0x2aa58f54ba5f35bd]) },
    },
    EllCoeff {
        lam: Fq2 { c0: U256([0x8e58bb5d0102b30e, 0x411a278718d63059, 0x9767e27b02a8da37, 0x100a541662b9cd7c]), c1: U256([0x3df2e168e7e5ea70, 0xf31c2d72004ca731, 0xd49cce6abd50b574, 0x078a2afbf72317e7]) },
        mu: Fq2 { c0: U256([0x0a1a67d6b48d87e0, 0x3333bc686d99388b, 0x1d8711d321a193be, 0x27e76de53a010ce1]), c1: U256([0xe1605e982fa50abd, 0xaf5f8f1b77341bf4, 0xc5cf10db170b4fea, 0x0762adef02274807]) },
    },
    EllCoeff {
        lam: Fq2 { c0: U256([0xba9048aee9fa0bc7, 0x00ab6b80a137b991, 0xf5433785c186cd11, 0x0ab519fd7cf8e7f9]), c1: U256([0xd3398c60aa1a74e2, 0xf22a344b90832f45, 0x017f7ac209532723, 0x023db979f8481c5f]) },
        mu: Fq2 { c0: U256([0xc2808a5d1ea6b11d, 0x235c3af5723b0e23, 0x3030030d26411f84, 0x122e78da5509eddb]), c1: U256([0x21a9bc3ec822f319, 0x2f09f0c7f1718c1e, 0xf5ee6dfa3bd3272b, 0x05a29c1e27616b34]) },
    },
    EllCoeff {
        lam: Fq2 { c0: U256([0x0873fceb8739511e, 0x69efbc15bc1ede48, 0x0d5a60533bd0ce78, 0x182c17d793eba74d]), c1: U256([0x1876ad8999516bc2, 0x89d51f2d83bf38d9, 0x7756322ea3dc0792, 0x1d0f6156a89a4244]) },
        mu: Fq2 { c0: U256([0x197be8f99707b88c, 0x0f562f326aba652f, 0xbf94286c245794ea, 0x25a358967a2ca81d]), c1: U256([0x48c01433e8b23568, 0x056beba1c028cbff, 0xd2e791f5772ed43b, 0x0083eb38dff4960e]) },
    },
    EllCoeff {
        lam: Fq2 { c0: U256([0x6493bb05aa009f21, 0x9473082dac6f8c21, 0x487e476a362a6665, 0x14f46a6ba1243bd6]), c1: U256([0xdabe5601b7b12a68, 0x6775f9cd9b8add3f, 0xb1b986d96fb8a192, 0x113ae2601d765cbe]) },
        mu: Fq2 { c0: U256([0xf5ecd27475489cfa, 0xfb2a4ecebf225822, 0xca145120516f71ea, 0x012d93bbeb835a98]), c1: U256([0xdb1b40abe2897bf0, 0x5aa7c0b186724f22, 0x66b5edd92f668234, 0x0c83cece792d52c8]) },
    },
    EllCoeff {
        lam: Fq2 { c0: U256([0xd79487620ff0b56b, 0x86ce0c8ad953522b, 0xed2f377fe771778c, 0x0886069f6266d3ad]), c1: U256([0xf445c66d8e0d1342, 0xeb1be209fe1e0b65, 0x414b99c57fe7e033, 0x0b5971f503ecbaf8]) },
        mu: Fq2 { c0: U256([0xaf5aba808b2b535d, 0x39f85ed03b33bba7, 0x24aad03ab85f60d3, 0x27e2b202e8f57e60]), c1: U256([0x728ab7256b81937d, 0xc999edf1448ac69a, 0x8431c1b8ba2bd0f1, 0x1c67308fc3ddba52]) },
    },
    EllCoeff {
        lam: Fq2 { c0: U256([0x6e469818521cd2ae, 0x59f8e19e4033c51e, 0xb71a4629a4696b27, 0x04f5744e29c1eb30]), c1: U256([0x60cb0649dca1c772, 0x97c6cf23a4f47bbc, 0x835f427106f4a6b8, 0x17ca6ea4855756bb]) },
        mu: Fq2 { c0: U256([0xc7eeadf511e67e57, 0xc8860f107f844a35, 0x08bb54fb0b3688ca, 0x1c7258499a6bbebf]), c1: U256([0x779f96946e518246, 0xd395dc1a10d269c1, 0xce6fcef6676d0dac, 0x2cf4c6ae1b55d87d]) },
    },
    EllCoeff {
        lam: Fq2 { c0: U256([0x3270d04867f58cd2, 0x8487cd2a884a8e34, 0xa3ef05fd88f379b0, 0x258991eb705ac10f]), c1: U256([0x7287aac422e9d492, 0xb4712af444bc1cfb, 0x28a93fa1c277783d, 0x256146a7dab15140]) },
        mu: Fq2 { c0: U256([0x6c98e21f117be641, 0xef09ff542d22da86, 0x8a6028ad944e6c4c, 0x234f73cd8304b33f]), c1: U256([0xfc32bb43bcf0e3d9, 0xf5ea7cfd91544813, 0x0e86ef2a0941411d, 0x0f2da64a27fa125d]) },
    },
    EllCoeff {
        lam: Fq2 { c0: U256([0x3c8cf525831674a2, 0x380a47c2bfa865ab, 0x15f521836b5064cf, 0x2a47af246a37cbe3]), c1: U256([0x86d01a0ff74664d4, 0x6393d9ac534ca32b, 0x1fa314c01bb5d385, 0x16e57cd474070622]) },
        mu: Fq2 { c0: U256([0x2f3180692a18d75a, 0xcf43bc4e03229a25, 0x854ed6bede5a0da1, 0x2d4614fc83bcde02]), c1: U256([0xf16b1a6b88d14aec, 0x313f4eb4c7b14cf7, 0xcd0c1cebbb55af23, 0x2276a9ff244c7ac6]) },
    },
    EllCoeff {
        lam: Fq2 { c0: U256([0x5c1cf8f4a0485e28, 0x5af1446bccf841cf, 0xb5077662d0ce9d75, 0x2b08658e9d5ba5cb]), c1: U256([0xa15685babd77f27f, 0x425782996ce62184, 0x5ff9bb7d74505b05, 0x007244563488bab2]) },
        mu: Fq2 { c0: U256([0xd344ac71275d961d, 0xad890d33ec778048, 0x1273984019753000, 0x27c2855e60d361bd]), c1: U256([0xe22af2f3a79a12da, 0xf6ff169a0a7a0071, 0xc84a6fd41c20759f, 0x23e7ef2a308e49d1]) },
    },
    EllCoeff {
        lam: Fq2 { c0: U256([0x431a33683d9d0b9d, 0x5b322ad87105024c, 0x12e23637b641ab0e, 0x2918e9e08c764c28]), c1: U256([0xd1f5417e451aeabf, 0xb053bbf626384979, 0xacfb499e362291d0, 0x2a6ad1a1f7b04ef6]) },
        mu: Fq2 { c0: U256([0xbe70c384080fc9f9, 0xfa5b66e6ba4db515, 0x5a983a6afa9cb830, 0x08cc1fa494726a0c]), c1: U256([0x99ed004284eb6105, 0x1d9c96b059c9af93, 0xef37f66b058b4c97, 0x2c1839afde65bafa]) },
    },
    EllCoeff {
        lam: Fq2 { c0: U256([0x7b0f4eb6657abc4b, 0x7c676bb306bf13a2, 0xf78d57f089bffdf0, 0x228e4aefbdd738df]), c1: U256([0x04ec964619823053, 0x9bb3bc094f41a40b, 0xfa3fb44f4a80641a, 0x29bf29a3d071ec4b]) },
        mu: Fq2 { c0: U256([0xff02bdc8a0e6aa03, 0x1cd73a9883823dcd, 0x79ac92f113de2925, 0x01ccdb791718d144]), c1: U256([0xd066db9a2a6046b6, 0xc7d001a5a074add9, 0x0ef3a70034497456, 0x27d09562d815b4a6]) },
    },
    EllCoeff {
        lam: Fq2 { c0: U256([0xbbeb4da8643b8aa6, 0xd55d79355eca1ea9, 0x13b7290356af0e24, 0x14ee54f10e36c703]), c1: U256([0x91a87b9c9725d2e2, 0xf87fd13df9da4915, 0x896c381c63710e77, 0x0a22f28145f84a09]) },
        mu: Fq2 { c0: U256([0xcf3fae7e5175ec14, 0xfb56d1aeee8701c5, 0xaa086af961f73a54, 0x0c801fc5be47cc22]), c1: U256([0x0d5cd2c2df424533, 0x6504b8e6e0eba062, 0x6e85a020ced27c48, 0x23e392a72aba79bf]) },
    },
    EllCoeff {
        lam: Fq2 { c0: U256([0x469dcca191d6743f, 0xb095b01faccebe45, 0xfda7d9466f6888ef, 0x0e9baf9389cad842]), c1: U256([0xec92c65b05c1584d, 0x59069e095706dbd1, 0xdebbd247ba645bf6, 0x063184708362f8c6]) },
        mu: Fq2 { c0: U256([0xb955a16a44f02a5e, 0x39e258d138da29bb, 0x22f00610dc722bfc, 0x2c8df801cb431b0d]), c1: U256([0x1edba3df3c40be44, 0x1b2b0d64db0c83e7, 0xd64d0fd796305b0c, 0x0b288a0c9a4eea31]) },
    },
    EllCoeff {
        lam: Fq2 { c0: U256([0x6101e29da3e869b8, 0x2e56aac2bfdfdae8, 0xf969a9b961a28b87, 0x1afdc719440d90f0]), c1: U256([0x686f13baa9b07266, 0xeee4443aee43c995, 0xbfa387a694c641cc, 0x104d8c02eb7f60c8]) },
        mu: Fq2 { c0: U256([0xb3593e798aecd7fb, 0x68e8691e8d451602, 0x69ffbefe7c5ac2cf, 0x2ea064a1bc373d28]), c1: U256([0x73bfe88a2b02326f, 0x3793fa4a6e7a6630, 0x5faadb36847ca010, 0x26c09a8ec9303836]) },
    },
    EllCoeff {
        lam: Fq2 { c0: U256([0xebac16adc1c50bdd, 0xc742aa1a3d038747, 0xe3706a783e99f73a, 0x17eac23b00b545ff]), c1: U256([0xd02abcbe502c4e37, 0xd8504f90dc25ff0b, 0x39b92e6ebb65e5f2, 0x2415b5f61301dff6]) },
        mu: Fq2 { c0: U256([0x6d15f37900db82ac, 0x98fadee39cdcb214, 0x96c3940e2f5c5f81, 0x2f662ea79b473fc2]), c1: U256([0x6de65e504ed4c57a, 0x93b00713c0fb9568, 0xec396c7c4275d4e4, 0x106d2aab8d90d517]) },
    },
    EllCoeff {
        lam: Fq2 { c0: U256([0x56921e3177c0b5bf, 0xbdd5d36449bbb4d8, 0x76d84d273694e662, 0x0ea5dc611bdd369d]), c1: U256([0xc530fa3c5c6fd7fe, 0xa41b38839e9fc3ad, 0x114bb0c0e8bd247d, 0x006044124f85d2ce]) },
        mu: Fq2 { c0: U256([0xdb4e40982a97c084, 0xe2f6b11d0a6e604c, 0xef485caa56c7820b, 0x280de6387dcbabe1]), c1: U256([0xf5ca9f8a18bf2e1e, 0x3136c142caceaf6d, 0xc5cce932cc6818b5, 0x12f1cd688682030c]) },
    },
    EllCoeff {
        lam: Fq2 { c0: U256([0x529525742b47ed31, 0x529a032283457a77, 0xb9668c56e6ca9360, 0x1f7893ddffce2b29]), c1: U256([0x38deba5be1420be3, 0xdf7b60b1643c191e, 0x839733ac9f390385, 0x086c5a0c654d426b]) },
        mu: Fq2 { c0: U256([0x38605dd786a0db4f, 0x1b51edfe2fb20a2c, 0x339bb334f679fba4, 0x0d2c93e392145c57]), c1: U256([0x968502e908153d27, 0x8b5996d342d4def0, 0x7f1fd7be17969e2a, 0x09db0eccb2db1e73]) },
    },
    EllCoeff {
        lam: Fq2 { c0: U256([0x85272847e6573f10, 0x4209b8021ea66938, 0x45a443085620bb05, 0x16561803ea339c54]), c1: U256([0xbd6173dabe2ab8dd, 0x57a0d91bec376654, 0x48528cac6016df9c, 0x2844a11002a758b5]) },
        mu: Fq2 { c0: U256([0x4f75285dbd14d7ec, 0x58b05df16e5b4bdd, 0x39129448eb5cd7df, 0x0019d30cebb6eb0d]), c1: U256([0x7bb931c3e526e72b, 0x7b07112834d95841, 0x36ba01b73e2a0472, 0x1e0cf51e36ec029c]) },
    },
    EllCoeff {
        lam: Fq2 { c0: U256([0x4ec5da65e465b09b, 0x98047528f3193bb5, 0xb1450efce90f6fd0, 0x27105be601094a9d]), c1: U256([0xca55a4e1031f6de4, 0x75aeef2e90949d42, 0xa87e3b24d9504763, 0x10c09da37109da02]) },
        mu: Fq2 { c0: U256([0x45ab52ea0b67cf9e, 0x5bd51dfb4319e15f, 0x758e21ba4d39bbd2, 0x16ef8b36d3eef612]), c1: U256([0x4b910ba8d8b4bfcc, 0x92e405c18ebeaa5d, 0x3b1fac72d1106c2a, 0x10073e4606c5db51]) },
    },
    EllCoeff {
        lam: Fq2 { c0: U256([0x41f95b6ea1d095bb, 0x9ca7cf50feebe929, 0x9c7962eb8bbeb95a, 0x290bdaf3b9a08dc3]), c1: U256([0xc9d4b93675495599, 0x4f0d51e1686cfa11, 0xb1d69e17b4b5ebf6, 0x2c18bb4bdc2e9567]) },
        mu: Fq2 { c0: U256([0xf6a04bfc98d71527, 0xe964a4d1017419b0, 0x80eba6ff02787e3d, 0x26087bb100e7ff9f]), c1: U256([0xc3f612c43a08f689, 0x291dba6917c4ee42, 0x7276bdda2df6d51a, 0x040a7220ddb393e1]) },
    },
    EllCoeff {
        lam: Fq2 { c0: U256([0x19040571a1d72fd0, 0x817a633f830d777c, 0x651b2c6b8c292020, 0x268af1e285bc59ff]), c1: U256([0x381c5bce077f443d, 0x9ae5438bede78baa, 0x540ff96bae21cd8b, 0x12a1fa7e3b369242]) },
        mu: Fq2 { c0: U256([0xe5a535d8736d4bc5, 0xb7c1075f797c0608, 0x375faf00f1147656, 0x0da60fab2dc5a639]), c1: U256([0x5cfbebdb30ce476e, 0xa09e8444610d2608, 0x5bc55890ff076827, 0x14272ee2d25f20b7]) },
    },
    EllCoeff {
        lam: Fq2 { c0: U256([0x2a8b63e1252d33c8, 0xec01ddc04847fc7b, 0x9e00376a8e9071f5, 0x2c64ec81736321ee]), c1: U256([0x29cea0f32a8c10c6, 0x42ac20ab09157d7b, 0xa8eeecd3d449e8e1, 0x08a75c4d7de5433e]) },
        mu: Fq2 { c0: U256([0x1b897d8003eadf78, 0x1f0e1688a116beb3, 0x67d3001f0020b75e, 0x0ab1663542776ea9]), c1: U256([0x5bd4618a4bd54056, 0xda2d67a40fa307d3, 0x642b120fc9583cb0, 0x0e7594c7b5f5df2b]) },
    },
    EllCoeff {
        lam: Fq2 { c0: U256([0x2ec2e9b0284fc029, 0xa3d50747140a2e21, 0x7e5b599767a1ba40, 0x10f5a15501800300]), c1: U256([0x4b88b4bb9fb60279, 0x158632e69aaefcaf, 0x9fe7581aa514bb6f, 0x29f662322f36cfdd]) },
        mu: Fq2 { c0: U256([0x607fd626ce1cce02, 0x4054449fb9b87bf3, 0xf12f20fc6d8f2ac2, 0x18acd74a92bda85a]), c1: U256([0x0fead6f676d178a3, 0x82dab6fa2d2b340f, 0x847ce357e0bd96b1, 0x13bf61e46d570699]) },
    },
    EllCoeff {
        lam: Fq2 { c0: U256([0xe82ea51362b79be4, 0x0ae44684a4058149, 0x734eba2621918a82, 0x0110a314a02272b1]), c1: U256([0xef5055df3c249613, 0xa1b3b7b7e2b43963, 0x409c246f762c0126, 0x19aa27f34ab03585]) },
        mu: Fq2 { c0: U256([0x620193f228031d62, 0x99a3ef0d179aad5f, 0x6ba32299b05f31b0, 0x157724be2a0a651f]), c1: U256([0xa50300e4bbc99137, 0xd8cea297a33b28d9, 0x262a51847049d9b4, 0x189acb4571d50692]) },
    },
    EllCoeff {
        lam: Fq2 { c0: U256([0xae4afc677ee37ed6, 0x9176f00429bd4381, 0x29ed43453f9a008d, 0x24134eb915104f43]), c1: U256([0xbb67e90a3e72bdd2, 0x6a6b5c1981597f82, 0xab3bbde5f7bbb4df, 0x19ac61eea40a367c]) },
        mu: Fq2 { c0: U256([0x2fb3199651aee2fa, 0xdb0104a3e30a7934, 0xf500f028a73ab7b7, 0x0808b50e0ecb5e4d]), c1: U256([0x53c31d942444d9d6, 0xf2cf48db55f28184, 0xf6dd80c71ab6e893, 0x13c3ac4488abd138]) },
    },
    EllCoeff {
        lam: Fq2 { c0: U256([0xbbeafa546f559b8f, 0x979471cfd1464269, 0xab7f7dcd1ac32b86, 0x06a38256ee96f113]), c1: U256([0x4e65f9bc41df4e7e, 0xd441a3adf14d5098, 0x350aff9be6f9652a, 0x1b1e60534b0a6aba]) },
        mu: Fq2 { c0: U256([0xa6cc50a56f023849, 0xba0962dd9e98507d, 0xcf8925e03f2bb5c1, 0x2b18961810a62f87]), c1: U256([0x37d4573e3f2da299, 0xc322796f3a4c61b9, 0x6f4c6c13fd90f4ed, 0x13f4e99b6a2f025e]) },
    },
    EllCoeff {
        lam: Fq2 { c0: U256([0x120ae892a72f3dcb, 0x4020135fe0115a79, 0x0ec67b5fc9ea414a, 0x1ee364e12321904a]), c1: U256([0x6f9429c1f2041cd9, 0xc1c2e97aa74d0966, 0x57ffe0951f863dd0, 0x154877b2d1908995]) },
        mu: Fq2 { c0: U256([0xd2d2c91cdd4ccca0, 0x2821d12000cbe5e4, 0xe6acea145563a04b, 0x18213221f2937afb]), c1: U256([0xf6ddeb2cb768a5ae, 0xc3568fcffe20afa6, 0x1a3b509131945337, 0x127b5788263a927e]) },
    },
    EllCoeff {
        lam: Fq2 { c0: U256([0xcdab4db3c83f7927, 0x0c70bde8e7c658ae, 0xfbf162264ca04ee5, 0x2a20f4565b7ff885]), c1: U256([0xa1226361f42683c0, 0x047296bc45b1c2f0, 0x9acdd892c48c08de, 0x27836373108925d4]) },
        mu: Fq2 { c0: U256([0xb345e6d4892676a7, 0x45d1606ec0ea9294, 0xcba74eca77086af2, 0x0f20edac89053e72]), c1: U256([0x2779a527a68a938c, 0xc109fab34c92a28f, 0x3a1c3c55ff9d20ea, 0x21c4a8c524b1ee7d]) },
    },
    EllCoeff {
        lam: Fq2 { c0: U256([0x5c5dd7018b27f85f, 0xeccb213bb54615a7, 0x3af42a1291ba5664, 0x0926bf992f3435b2]), c1: U256([0x9cb9478084e9b3f2, 0x640266c4dfaa159c, 0x3a94836b4fe4ca42, 0x2a1daf2ff030744c]) },
        mu: Fq2 { c0: U256([0x6110dd33bcd40868, 0xab42c38493945d3a, 0x3eaf1665f00aa8d6, 0x043ad294493047c1]), c1: U256([0x9e3cdeb2fbddfa22, 0x351e234465dfd48a, 0x9073abc212d651ee, 0x2738c70fbc22b1df]) },
    },
    EllCoeff {
        lam: Fq2 { c0: U256([0xfb1f884a1c64d648, 0x66d590f0175ff1a8, 0xe04f9f0b5dc55e04, 0x141306be18b98f72]), c1: U256([0x8518421c4ba1bbdd, 0x8ed0920183cdac93, 0x0af29f2e4244faf6, 0x11c4f4110d6de8d8]) },
        mu: Fq2 { c0: U256([0x369beb8dfc1fc3f6, 0xe9998d2d913b4016, 0x849bfd7159266b09, 0x15294b823ce53568]), c1: U256([0xa2606b5aa41e4af5, 0x63660d5c097e504d, 0xd0b6f77eb897c2f5, 0x147a7aad05a208f5]) },
    },
    EllCoeff {
        lam: Fq2 { c0: U256([0xdb681d35f71a159c, 0xdee75700ddb4db99, 0xf71a330019414e6f, 0x14d9838e7d1918bb]), c1: U256([0x71951a5f2c653710, 0x57313982203c8bac, 0x9fc93f8da38ecc29, 0x07b6d981259cabd9]) },
        mu: Fq2 { c0: U256([0x5be0cc45d48ca6af, 0x0eddfc56a7297cdb, 0xa07b4b025ebe6c96, 0x0ef2a5c30ef00652]), c1: U256([0xd860e9122b36ecd7, 0xcbf80edab7f05c76, 0x407d6522e1f9ce2b, 0x197625a558f32c36]) },
    },
    EllCoeff {
        lam: Fq2 { c0: U256([0xdec94801e48a6ff7, 0x34e5b969b0f04df9, 0xdc59d087c627d383, 0x03d36e11420be053]), c1: U256([0x01aa1586189e0215, 0x83ab5282c80f0700, 0xff849fcbbbe7c00c, 0x2a2354b2882706a6]) },
        mu: Fq2 { c0: U256([0x0f08b6c7dc78adb2, 0x1551d00348cf70c8, 0xc6632efa77b36a4a, 0x0c2d3533ece75879]), c1: U256([0x6617416a0b76ddaa, 0xbed29a5063e82ba2, 0xdaceb24adda5a049, 0x1a82061a3344043b]) },
    },
    EllCoeff {
        lam: Fq2 { c0: U256([0x2d4cada0e8f4e370, 0x245a4fdb2ca18b78, 0x0546c2b2e8470ae9, 0x06d1faed8fb8fa9f]), c1: U256([0x8c345b6922044040, 0xe91faa625c92cad9, 0x0ba0d4352d014164, 0x2b73fe4acb5ae0f8]) },
        mu: Fq2 { c0: U256([0xe8db647c72d799ee, 0xe1520267adf68ea3, 0xe2b6ac90a892cfe1, 0x20ee0abaf5e0d4dc]), c1: U256([0x4e34f83ba939b208, 0xe3677c9ebd10ae8e, 0x1ca54586350ba177, 0x2443203cb4c7bca3]) },
    },
    EllCoeff {
        lam: Fq2 { c0: U256([0xbd36fb441d003771, 0x3c1e3f0c36a76b53, 0x8f63549097931708, 0x11be202bb9010874]), c1: U256([0x484579f8581f5e94, 0x0ba48b7bdd2f49bb, 0xdf639a935b537a64, 0x14afbd1dd6381914]) },
        mu: Fq2 { c0: U256([0xf0b2817b71326669, 0xad391dbe4265116b, 0xa434e93ff813f7a8, 0x15d4797d08fcd147]), c1: U256([0x6001b11f9e06d340, 0xdcb6751127ac9166, 0xd65db556d2e3198b, 0x25a375d91389a6a2]) },
    },
    EllCoeff {
        lam: Fq2 { c0: U256([0x8300de3a7714e6ae, 0xf37fbc34a576408f, 0xe1072c9a16f202ec, 0x1b0cb1e2b5871263]), c1: U256([0x4694b663286e231e, 0x2508f7152128e231, 0x54bea71957426f00, 0x036ecc5dbe069dca]) },
        mu: Fq2 { c0: U256([0x8f9d5870957850ce, 0x538fe9b817c77cd8, 0xb7f4ec2bc270ce30, 0x0766279e588592bf]), c1: U256([0x18de2f30fa650122, 0x53c126c61b6caddf, 0x40b77237a29cada2, 0x074ff1349b1866c8]) },
    },
    EllCoeff {
        lam: Fq2 { c0: U256([0x3eaeb4c167709bcd, 0x2dbe5cefd9b3e0be, 0xc0317843d7287bb5, 0x082220659093d80b]), c1: U256([0x67adb04d3927aa05, 0x686949e93c73867a, 0xef14cc703dfbf52a, 0x0ac75daf6572f9cf]) },
        mu: Fq2 { c0: U256([0x29e28a84b27495ee, 0xda1aff48a70aea2b, 0xfe79368fd5a59d2c, 0x1d4be5448fb4cfca]), c1: U256([0x9c971cfcd57112cb, 0x7ea9321dde27136f, 0x2e5c62a9eafef73a, 0x020760e6c7676c38]) },
    },
    EllCoeff {
        lam: Fq2 { c0: U256([0x000a86b76cc1b685, 0xfd315bfa63719989, 0x679e4b369e8741ec, 0x2a3ea746d739463d]), c1: U256([0x67054f242ea555a5, 0x6a09a20c2e723513, 0x10b968f73f3bce0d, 0x2807c25d4793da4d]) },
        mu: Fq2 { c0: U256([0x9cc13a7fd4dee739, 0x3fa6099f6c3d8f3e, 0xc00421d2e49b826a, 0x1697f74d1c900d44]), c1: U256([0x6b6360ee689aa455, 0x46622c37890556d6, 0xa8525537ff9c3219, 0x0a31ad06420209a3]) },
    },
    EllCoeff {
        lam: Fq2 { c0: U256([0xa010850958f41ff5, 0x18bafe8e867cced8, 0x6a37fdb2b8993eed, 0x021b9f782109e5a7]), c1: U256([0x650618e66de38d0f, 0xdbe10ba17307477d, 0xacb622ce92a7e393, 0x236e70838cee0ed5]) },
        mu: Fq2 { c0: U256([0xaaf5dda0f4af0f0d, 0x2bd51e74b564a308, 0x55fc71e2f13d8cb1, 0x294cf115a234a9e9]), c1: U256([0xdf55c135b87f35f3, 0x9b85ec9bbd166057, 0x0f9f29b6c50f1cce, 0x2e8448d167f20f96]) },
    },
    EllCoeff {
        lam: Fq2 { c0: U256([0x05bb953b2c390b8a, 0x485c707ededaff32, 0xe1a899da21c1dafb, 0x1ec897e7a041493e]), c1: U256([0xcd4d3202b34089e0, 0xd7532305f52c3c30, 0xc652aa1ff533e1aa, 0x2a1df766e5e3aa2e]) },
        mu: Fq2 { c0: U256([0xe19d79b234daaf3d, 0x650feee17ac695d3, 0x5ce2f92666aec92a, 0x21ab4fe20d978e77]), c1: U256([0x29a1aed4e0798664, 0x27ff5edea64a913a, 0x66bc208b511503d1, 0x2389ba056de56a8d]) },
    },
    EllCoeff {
        lam: Fq2 { c0: U256([0xedcffd6e81c9d238, 0x0c3766dbe768953d, 0x6dc334ee154e6803, 0x0a5403aa24166d07]), c1: U256([0xc1c26a6abc472eb1, 0x7b51a7a2b14f3999, 0x192d54d65152dbe5, 0x2cf25ebea398c2fc]) },
        mu: Fq2 { c0: U256([0x61c5d75f099fb79a, 0x08fa789e830fd850, 0x0b1ef7798e615649, 0x0885bb6071c6cf63]), c1: U256([0x5e148701e0ecfc2e, 0x742ac364fc944fa3, 0xc5de03d6001199d9, 0x2522db76e8eb9340]) },
    },
    EllCoeff {
        lam: Fq2 { c0: U256([0xa02097b1f9d1c3d7, 0x7c32c270683c0bcd, 0x38086f9b43d75684, 0x06d77a7b7cfa58c3]), c1: U256([0xe8a5464f85a04f29, 0x34acf294041e0578, 0xff2891c591ac648a, 0x0b1b1ace1a2df2a7]) },
        mu: Fq2 { c0: U256([0xaaf752e0447b26e7, 0x74429e7a1d6c93ef, 0xb0756f91386de260, 0x0d9a1c9a58676d12]), c1: U256([0xf98fe7635a012ec4, 0xd496d475bd2b30ca, 0xb04bbcb9c0845a78, 0x24d168652448b6c1]) },
    },
    EllCoeff {
        lam: Fq2 { c0: U256([0xc6dccb87637018c9, 0x289079e2386d7b23, 0xfed2ea478e9a2210, 0x100aa83cb843353e]), c1: U256([0x5f049d04c3dc5ce7, 0x3ffcc6f7229c5c28, 0x28110670fe1d38c5, 0x1778918279578f50]) },
        mu: Fq2 { c0: U256([0x8a17a1f1627ff09d, 0xdcc402ece9ad2c7b, 0xedff5563c3c3e7d2, 0x0a8bd6770b6d5aa8]), c1: U256([0xed5c04470b4e8a3d, 0x7e1e1aa266c5c1ae, 0x846e73d11f2d18fe, 0x10a60eabe0ec3d78]) },
    },
    EllCoeff {
        lam: Fq2 { c0: U256([0x85be1f6c205257ef, 0x77fd487088ca191d, 0xd0cecf5c5f80926c, 0x16ec42b5cae83200]), c1: U256([0x460752b94916186d, 0xfb1353ac154cba82, 0x564f6bebac05a4f3, 0x2d47a47da836d1a7]) },
        mu: Fq2 { c0: U256([0x50bd64b4674f42ba, 0x79bf4163b39c4d61, 0x93c967a38fe86f07, 0x1a51995a49d50f26]), c1: U256([0xb7e304bbb0450608, 0xd5560ea4eb7bdec4, 0x11fc9a124b8c74b3, 0x0bfa9bd7f55ad8ac]) },
    },
    EllCoeff {
        lam: Fq2 { c0: U256([0x85cf0c0ce5e07a51, 0xcfb01b0c2fdc574c, 0xd2439bf7b00bddc4, 0x125c3bbdeb0bd2da]), c1: U256([0xbae53cafcb5ef55d, 0x48f5e4de9d664714, 0x495c017247908535, 0x2ce5e2e263725941]) },
        mu: Fq2 { c0: U256([0xfe88c9124aee3774, 0xd520579f98071eb7, 0xc3f66947a52bd2f6, 0x2eaf775dbd52f7d3]), c1: U256([0x48e21db2061dca92, 0x1c18543123e55949, 0xd0ffa6f6c7729053, 0x0604c085de03afb1]) },
    },
    EllCoeff {
        lam: Fq2 { c0: U256([0x15f6bda39d4e005e, 0x6ba2aac5eec2912e, 0x2b8610c44d27bdbc, 0x078ddc4573fc1fed]), c1: U256([0xa11ea21de015229d, 0x544f4af148099a0d, 0x5fe937100967d5cc, 0x2c9ffe6d7d7e9631]) },
        mu: Fq2 { c0: U256([0x96ef1ae37ceb7d03, 0x580e6e9ca70d2512, 0x02adadcb7d219bb1, 0x180481a57f22fd03]), c1: U256([0x631037dd933eb72a, 0x92a77d29acf46db9, 0x8a58491815c76562, 0x261e3516c348ae12]) },
    },
    EllCoeff {
        lam: Fq2 { c0: U256([0x47204ed8ab96ac91, 0x36a23ea3cb45864b, 0x3f3a05078ae56754, 0x1ca4adf082fcb32e]), c1: U256([0x940dfa8cc7d2f515, 0x53a2b18794098c6e, 0xadc6e533fb285534, 0x2f8594a6c2872014]) },
        mu: Fq2 { c0: U256([0xbf39b20a1bc0abb7, 0x24574a62c2d36a7c, 0x62d8f730bc689c81, 0x23cb201d4b644540]), c1: U256([0x9acd352adc21afdc, 0x5682d5c62cdf523d, 0x7a6414e5f6bb213c, 0x03450ce1d945169c]) },
    },
    EllCoeff {
        lam: Fq2 { c0: U256([0xf6dc17ec4a873e4f, 0xf20ca5b4cfa7caaa, 0x4154e148ed5d104f, 0x16cb82e7e26b0e4c]), c1: U256([0x06811a3085cc0092, 0x91ec13a1b5803cbd, 0xf0aac9fbd129daeb, 0x13a8814c16ce3011]) },
        mu: Fq2 { c0: U256([0xb0b5ed3a37ea2afb, 0x6cec03305dc78349, 0xac54c8b69fe47bba, 0x1634d0167bc6af94]), c1: U256([0x12ae3b2d424560d6, 0xb2180f9c6559114c, 0xe446dc86b079c8a6, 0x2860ec1b6670adbb]) },
    },
    EllCoeff {
        lam: Fq2 { c0: U256([0x95e7ccd4b460dace, 0xe91301d565b71fe6, 0xa6ceba62ef334e6f, 0x299f578d0f3554e6]), c1: U256([0x30a274e7ecf0cfa4, 0x967797aaaf781dd0, 0x2095020d373a14d7, 0x06a7f9df6f185bf8]) },
        mu: Fq2 { c0: U256([0xa67d130a0b274df3, 0xc67700898e91e2db, 0xe192a19fce285c12, 0x06e9acf4205c2e22]), c1: U256([0xb5f9c77d667189bf, 0xd5242ca9bcd5c206, 0x0656a7e2ebc78255, 0x25f43fec41d2b245]) },
    },
    EllCoeff {
        lam: Fq2 { c0: U256([0x7094d3bb795a11dc, 0x5b83f929c465e4fc, 0x98e97843e169a3ce, 0x0b17f984b8acf01e]), c1: U256([0xe36a8ada758fed06, 0x8fda14bcb56c9b08, 0x68e5f623a04fbf2c, 0x231fcc7029c0cb6b]) },
        mu: Fq2 { c0: U256([0x561e57147863f915, 0xc531bfc3815578a8, 0x73f240f2b7134dc0, 0x24c849fff38c29ec]), c1: U256([0x896bbfa8612c9825, 0xe83a0e54735b3211, 0xd9c39831950c2df4, 0x02e561f5c9637780]) },
    },
    EllCoeff {
        lam: Fq2 { c0: U256([0x5865e842e10c8f97, 0xb9dcba33519d3f6f, 0xcd4290dbd2deb2d2, 0x076169b09672e2ed]), c1: U256([0x63118f4925964659, 0x79908606f624c6cf, 0xa7b7fccd8a084bdb, 0x034a6b061aa82776]) },
        mu: Fq2 { c0: U256([0x8a58eaecc7c8b4c1, 0xe2c017a6ef9c9132, 0x661965c488842211, 0x103bfa5bfa4a35be]), c1: U256([0xab78067279e98cbb, 0xa14af9a07bd00f49, 0x83bf7ec7487ee6cf, 0x1d0948b0ce8ae897]) },
    },
    EllCoeff {
        lam: Fq2 { c0: U256([0x50ff49d30e49f74a, 0x68f14151b15bbaec, 0xc90a8c79fb045c54, 0x25e47927e92df0e3]), c1: U256([0xd5d40dfb8c7b4d5c, 0x8c1953f257f66909, 0xea5265282e2139c4, 0x2d7f5e6aff2381f6]) },
        mu: Fq2 { c0: U256([0x189a3c8832231394, 0xd47335872a2f573b, 0x738abc15844895ff, 0x20aa11739c4b9bb4]), c1: U256([0x14f1ff4cce2f65d1, 0x06a6dd7e51695ec6, 0x6765aae6cb895a24, 0x1126ee431c522da0]) },
    },
    EllCoeff {
        lam: Fq2 { c0: U256([0x09f1518b05fd21c6, 0x710770e89214fc32, 0x9bc8ce4f56423009, 0x032445cc6972799c]), c1: U256([0xcd9cfae3644d22e6, 0xcfaf8c9693ef401e, 0xce5a741a9847a144, 0x0f7a814d5726da4a]) },
        mu: Fq2 { c0: U256([0x86f163b133a91c0c, 0x672c6a32d19264d9, 0x529dc5ce4b193c0f, 0x2e9a118959353374]), c1: U256([0xf45072cc9e85e412, 0x374f04863d97d6e8, 0x4dafecb04c3bb23c, 0x0a174dd4ac8ee628]) },
    },
    EllCoeff {
        lam: Fq2 { c0: U256([0xadcf27bceb305c2c, 0x52d8cba398d8b0c4, 0x859afa9c7668ed61, 0x29e7694f46e3a272]), c1: U256([0x365594307ba97556, 0xafe5b49b1d970845, 0xd002d93ad793e154, 0x12ca77d3fb8eee63]) },
        mu: Fq2 { c0: U256([0xefb8268e20d0e337, 0x19f087669f2934fa, 0xbc4b5e1ec0568813, 0x2e103461759a9ee4]), c1: U256([0x7d6b43000e2466b6, 0xe8925fa67adc6cb8, 0x65e5cefa42b25a7e, 0x2560115898d7362a]) },
    },
    EllCoeff {
        lam: Fq2 { c0: U256([0x49f5cd08daab4a1b, 0x9487d18353288cf5, 0xb0c2c9c5431ff710, 0x1ba7eb5947b50832]), c1: U256([0x3689f6b6869b5c53, 0x3afc50ffbcd893d4, 0xe2da6d942bec861a, 0x29f6748f3019016a]) },
        mu: Fq2 { c0: U256([0x01a58754dca28ea3, 0x15a72b30b35be667, 0x11ee06a20c20c310, 0x2df28a4fa9f5b355]), c1: U256([0x3d17d6249ad31886, 0x41c8f2a05f0885e4, 0xc4122604cd7d9a5d, 0x0ea290ba4e993b7e]) },
    },
    EllCoeff {
        lam: Fq2 { c0: U256([0x97435fb2cf290d40, 0xd68f8815203ba1a7, 0xa66969fcb446e039, 0x05359130c7a9d2dd]), c1: U256([0x5e93b4466dffcc29, 0x38a4e1d3cc8443b1, 0x4c5992b5816f0c3c, 0x01626bcdb5d6bbcc]) },
        mu: Fq2 { c0: U256([0x6a35cf0986e54869, 0x310ed472f48ddd6a, 0xe6483f8874acd90a, 0x0921e6179681bc33]), c1: U256([0x2cc0c6c69bc1d8a1, 0x0b3211f6e862c9f5, 0xed36cba3b9cf68c8, 0x1dc96c217b09be05]) },
    },
    EllCoeff {
        lam: Fq2 { c0: U256([0x96207b802168341b, 0x66cc49ce92c09e47, 0xd2d9d6acffd78290, 0x0c89c2d0a7b2c81e]), c1: U256([0x6cdb6f3efe778c7f, 0x4cf062eb47e3c1cf, 0x66b347099b643679, 0x18b4ccc64ae0a857]) },
        mu: Fq2 { c0: U256([0x6a73b2740c71484a, 0xb28e3c9c7d579360, 0xa0070135ca2dc571, 0x1bc03576e04b94cf]), c1: U256([0x875e638c10f16c99, 0xbb9f92251ba85b29, 0x158f2f2acc3c2300, 0x042d8a8c36ea97c6]) },
    },
    EllCoeff {
        lam: Fq2 { c0: U256([0x07643cc2415c3f61, 0xd9153445930b2a6b, 0xd497b230a799a1ff, 0x2fc525b509fa1802]), c1: U256([0x747ac23ae368fa38, 0x1f83eb5935c1921a, 0x4069a2384ceb2632, 0x1720da20b3b6ece0]) },
        mu: Fq2 { c0: U256([0x2bcdd7206b128eda, 0x9c2b2d058e486c63, 0x58881fb730305d78, 0x123cef2a09ffab16]), c1: U256([0x5b2bad38bed9e949, 0x0b5a240b4f4eba80, 0xa8d5967bd915b9e9, 0x131ae81d45f43ae4]) },
    },
    EllCoeff {
        lam: Fq2 { c0: U256([0x246999a619b83eaf, 0x56d258aaf6971028, 0xcedfa3456356061c, 0x0bb1254cd78e9781]), c1: U256([0x19b491be173a3f19, 0x33fa518e1024ce29, 0xe5a1890427dd69da, 0x18e5b069966b7a95]) },
        mu: Fq2 { c0: U256([0xeea4456a236abadf, 0x624efc915c9db248, 0x3fd6cb7bb89afc67, 0x0e0e54c7c48de922]), c1: U256([0x41a6e3262c7afe0e, 0xcf08692bed62bda8, 0xcb97adac5c01ab56, 0x28010f4b2a9f9657]) },
    },
    EllCoeff {
        lam: Fq2 { c0: U256([0x7d9299e582033136, 0xda35a56e348e1535, 0x53578c46b15abb39, 0x1043b711f86bb33f]), c1: U256([0x29b75217f0518e7c, 0xa406024d9fa230a6, 0x77012a4bb8751322, 0x121e2d845d972695]) },
        mu: Fq2 { c0: U256([0x1f21d9dfac35eb10, 0x1fb86c1a5600f2d5, 0x6fde61f876fb7661, 0x2bf4fbaf5bd0d0df]), c1: U256([0x6161aaffdae95324, 0x45692464d732aa0b, 0xb3c4f8c3770402d2, 0x2a0f1740a293e6f0]) },
    },
    EllCoeff {
        lam: Fq2 { c0: U256([0x1aaa98ab59728940, 0xaef2f53ea9e2efa4, 0x163c0425f66ce72d, 0x2feaf1b1770aa7d8]), c1: U256([0xc0a79b6ac2c4c063, 0xe312e0323bb7afd3, 0xee5cb42e8b2bc999, 0x1af2071ae77151c3]) },
        mu: Fq2 { c0: U256([0x8956d7ceb2b162e7, 0x1a943ded1cef1c0d, 0x202b4af9e51edfc8, 0x0c9e943ffbdcfdcb]), c1: U256([0x798b0a18d5ad43dd, 0x099af6b8e18b1b34, 0x55e8237731941007, 0x1472c0290db54042]) },
    },
    EllCoeff {
        lam: Fq2 { c0: U256([0xe8cca77ed4456608, 0x21b76b1fb3842f03, 0xa6740421ce8f158f, 0x1f2254c983599af8]), c1: U256([0xedb3b8ca4a4e2c18, 0xc953462cdbc0b4d2, 0x6a0e141e993c3c1d, 0x267f02cf1956d131]) },
        mu: Fq2 { c0: U256([0xd6a987d73e5f9901, 0xf0f2012efb8db584, 0x3352e831d244179e, 0x032d214d0d8e09dc]), c1: U256([0x672196eabb21b98e, 0x591c0730bd7b8de6, 0x42de1851c9ea96ba, 0x0518ca7e750943d2]) },
    },
    EllCoeff {
        lam: Fq2 { c0: U256([0xfebbc11e465b5c32, 0x6d6d717413feb14f, 0xcee574580d5d9855, 0x27a9769def120a91]), c1: U256([0x608849694e41603f, 0x9da0c5e96652f8d5, 0x3ef3bcbe65c0cfe7, 0x2b2d961e785a4123]) },
        mu: Fq2 { c0: U256([0xf10e98ca0b8825ea, 0x2a5922bbeea02879, 0x83c0b97c2efa0038, 0x071b4d835afffd33]), c1: U256([0x707aeb944eb3dc38, 0x98361303ebf4cefd, 0xcabbb962e71906ca, 0x0751fbabce9432df]) },
    },
    EllCoeff {
        lam: Fq2 { c0: U256([0xa3ee208f990ff3a8, 0x72b9ea93b9f05ffd, 0x6201d08440b28ea6, 0x1ed60e5a5e778b42]), c1: U256([0x37854c9c00582d36, 0x55adb7438e8468b9, 0x7888fa8b2850a0c5, 0x0d1342bd01402f29]) },
        mu: Fq2 { c0: U256([0x974d45ec754b3873, 0x835dd28bf5c4c66a, 0x34322544ed59f01c, 0x10fe4487a871a419]), c1: U256([0xf7c13d6340069716, 0xe8b2c83bedf4af2d, 0x8592eea593ece446, 0x12f9280ce8248724]) },
    },
    EllCoeff {
        lam: Fq2 { c0: U256([0xd45f1bb04403139f, 0xf2f7e5b8e67f72c6, 0x9233e2a95d3f3c3f, 0x1f931e8e4343b028]), c1: U256([0x7af71803ce3ca5ca, 0x0b503ea420ef5390, 0xd99b6637ee9c7315, 0x1c9759def8a98ea8]) },
        mu: Fq2 { c0: U256([0x9089d224822fad53, 0x062f3e50a0a3b24c, 0xdfa2081342a7a895, 0x185e8cf6b3e494e6]), c1: U256([0x94b29d0ba799e476, 0x7f3d0f8f8752a123, 0x1493421da067a42e, 0x067e7fa3e3035edf]) },
    },
    EllCoeff {
        lam: Fq2 { c0: U256([0x5464e5e774ae7ba0, 0x4bb68fc76d6138c9, 0xe6ca73a5498e4ccd, 0x15bf8aa8ed1beff6]), c1: U256([0x134ed405b4966d3c, 0x537fe558abd7c55a, 0xe69dd725ccc4f9dd, 0x2df4a03e2588a8f1]) },
        mu: Fq2 { c0: U256([0xde0355ffc2480d46, 0x028c23587cf42890, 0xe33c2ad9627bcb4b, 0x2a18767b40de20bd]), c1: U256([0x87fab560f3d811c6, 0xf2ccdcf779737d4a, 0xa88fee5629b91721, 0x2b51c831d3404d5e]) },
    },
    EllCoeff {
        lam: Fq2 { c0: U256([0x667779c681b3f2cc, 0x9ba3325f9329778c, 0x35d2cb5e3cc571c8, 0x2a6e80b94946ad18]), c1: U256([0x1903324309ab1120, 0xc33ef25b9de84d20, 0xcf5018092bee6ae3, 0x289d83c69d492a4f]) },
        mu: Fq2 { c0: U256([0xd4a8dc5d0f08621e, 0xeac4702528c7fbc6, 0xa7cdf7017fcb9679, 0x02de2506d85986b7]), c1: U256([0xf39fea3bb32c802a, 0x07a99255628c8017, 0x842f9ef3b5d54ce2, 0x10121cbeaa7909c6]) },
    },
    EllCoeff {
        lam: Fq2 { c0: U256([0x8031474a3b423268, 0x3f9e2a1b9b950776, 0xb81e482d6e3394e1, 0x17c540ddc68d6bd6]), c1: U256([0xa7e617763b851150, 0xde69bbd0954e826d, 0x9f52f9aee35287d6, 0x30280734edc7f544]) },
        mu: Fq2 { c0: U256([0xecad83062fbdd4fa, 0xe951a79955f11351, 0xf3a92865389922dd, 0x1545d2141b176f87]), c1: U256([0xbd0cbc907700f558, 0x8417186a86077553, 0x0e63eb8e5397e099, 0x1a812f9ea4c5824e]) },
    },
    EllCoeff {
        lam: Fq2 { c0: U256([0x05db036c10fac771, 0x15d5e419ce78fc65, 0x61f8c0bc7f60ad64, 0x059009c5cf9ea663]), c1: U256([0xfc34d64ba053b914, 0xc5a6bc97b3b3f697, 0x317af5815ce5bfff, 0x23f97fee4deda847]) },
        mu: Fq2 { c0: U256([0xf7a02674ac2fa642, 0xe203689cf559e09c, 0x4fa7548b79cdd054, 0x2173b379d546fb47]), c1: U256([0x51caccff9da0f78f, 0xc4894f55758feb5b, 0xd7f37a1008233b74, 0x0917c640b4b9627e]) },
    },
    EllCoeff {
        lam: Fq2 { c0: U256([0x946b796842cfecd8, 0x6b0fab8272548e0d, 0x78b54b355e3c2647, 0x2dc9f32c90b6ba31]), c1: U256([0xa6fc90414320753b, 0x33ce5a08a943be83, 0xd708fde972410958, 0x142111e6a73d2e82]) },
        mu: Fq2 { c0: U256([0x65ec5f28781e30a2, 0x0ced6ccec79e8d54, 0x0697fb9430b9ad05, 0x1a9d647149842c53]), c1: U256([0x52559362586725cd, 0xe64806de9bab4969, 0xbe78e5a416d9665b, 0x147b550afb4b8b84]) },
    },
    EllCoeff {
        lam: Fq2 { c0: U256([0x13fe6cdd7f843391, 0xe27d8d8e1422e110, 0xfb96092ab69fc530, 0x00e39e04564fedd0]), c1: U256([0xb4db192e11192788, 0x4a15ce0dbd4e81e3, 0x805257d3c2bdbc34, 0x10ddd4f47445106b]) },
        mu: Fq2 { c0: U256([0x0b693ec75bce04e1, 0xd26e4d6987ab7f75, 0x128ba38ebed26d74, 0x2f1d22a64c983ab8]), c1: U256([0xf5c8335183649f77, 0xe320413374207c17, 0x7144cd3520ac2e1b, 0x0b38d0645ab3499d]) },
    },
    EllCoeff {
        lam: Fq2 { c0: U256([0x9c697b0ab07f35bc, 0xd6b623af49173a88, 0xdcffb65f4b4c21ce, 0x1366d12ee6022f7b]), c1: U256([0x62f7a79b89c49b5c, 0xed7353f5285fdce3, 0xae9358c8eaf26e2f, 0x21c91fefaf522b5f]) },
        mu: Fq2 { c0: U256([0x6436e3b18c64964a, 0xd0510599748798f9, 0xfc3bb221103d3966, 0x167859ae2ebc5e27]), c1: U256([0xbb30e23fa7eba05b, 0x1c90ddd5e3b55b05, 0xa5fc8b7f7bc6abe9, 0x0e0da83c6cdebb5a]) },
    },
    EllCoeff {
        lam: Fq2 { c0: U256([0x0ead18c25282c6d3, 0x7754b5cfe75a152a, 0xb0d72c10d07a8d40, 0x20edfb4c3eb32f52]), c1: U256([0xd4662163c09e342a, 0xf25797789e44d92f, 0xf8c146fa613ae972, 0x1d47df2cd9d145c0]) },
        mu: Fq2 { c0: U256([0x1f1ac24c4980ace8, 0x266a6df2a60a29a4, 0x4dfe8eccc89b694d, 0x0d9fb0aa54d9a656]), c1: U256([0x2644b9065d8a67ad, 0xcdd31e57827e8604, 0xff36cdfc51e3cc6d, 0x167350a55193a421]) },
    },
    EllCoeff {
        lam: Fq2 { c0: U256([0xc5190e5b9c54e8b8, 0x18bd459342d50f87, 0x30a3dae8f1b7feea, 0x2c1b731efdde1104]), c1: U256([0x181b1fa31ea35921, 0x05eeb65ec9dc73bd, 0x7e012bedaf078848, 0x0a8b49c9032dde38]) },
        mu: Fq2 { c0: U256([0xa8e7a4e69f34b813, 0x723f87f16e3888c7, 0x922a7f9595e148f8, 0x107dd0c6e3318594]), c1: U256([0x758caebb29bc4e46, 0x4fd85d5950d7c736, 0x49bd0b76c50cb4b1, 0x2f92cf11e19226e9]) },
    },
    EllCoeff {
        lam: Fq2 { c0: U256([0x6b9fe7ab67715802, 0xd3e9068106a21c4d, 0xb35424ba3c0f8ef7, 0x2e1946e9dc8044d7]), c1: U256([0x6e35db30d332284c, 0xbf0d5ac3e63bdd89, 0x72b1bc1b77fbc13b, 0x28a382d361c558e6]) },
        mu: Fq2 { c0: U256([0x6de800cb8633a495, 0xacb8dfa48e9fa38d, 0x2b804750248238b6, 0x2765dd99cd20ed5a]), c1: U256([0xb271977c5295e622, 0x289e5d279100be79, 0x09152513172a7df2, 0x15e2cee5b4559489]) },
    },
    EllCoeff {
        lam: Fq2 { c0: U256([0x2aef822e7c699093, 0x9c66ef7ef2f6957c, 0xc0df4c1538f98cc8, 0x249ed86afb7fbc7e]), c1: U256([0xdeaba06fc4e892df, 0xd5cbcc84624bc714, 0xfc2a7b1769f1e083, 0x1c43fd864769a2a9]) },
        mu: Fq2 { c0: U256([0x53f04b0a9a3dba10, 0xa759cfaf93c152a5, 0x96c08b23df9a462c, 0x282a4570ed94c48b]), c1: U256([0x9daa9f1546cb984d, 0x20294e2bcda09312, 0xce343f2f28e4f0bd, 0x25e35f07bde41372]) },
    },
    EllCoeff {
        lam: Fq2 { c0: U256([0x4110ecb05bea6b49, 0xb7af161fffb70a61, 0x249d4ec8c2f3100e, 0x19b2a40afc41414c]), c1: U256([0x26c0eca13704acd5, 0xb2d4057c615271ba, 0xe666266a2d004be9, 0x039a425164665132]) },
        mu: Fq2 { c0: U256([0x91f960f3a29e5235, 0x04ef45d66ec5aed3, 0xda65b06637d177f3, 0x0251069d2887d00f]), c1: U256([0x2e16e8abc7e63816, 0x7249482dd40f1cfb, 0x15d120b6a7235968, 0x0006b2653181f3d0]) },
    },
    EllCoeff {
        lam: Fq2 { c0: U256([0xd97cc9375ab95973, 0xb75a8d7340a6e599, 0x54e2e48f355c70d6, 0x113c622637e07a6a]), c1: U256([0xe2445ae991f83bc7, 0x91def42bf624320b, 0x60f98b28a65dc63c, 0x16f8e70b657b3a8c]) },
        mu: Fq2 { c0: U256([0x83d0f1e1f7b92860, 0x505ed4e96ac8e7d2, 0xd98d171425508466, 0x2de51351c5f0d4b1]), c1: U256([0x8cb3e8c4ab3c8154, 0x36fbd478cd6a8d62, 0x653d8593a98bc5c3, 0x1ea2b20fbead9e9d]) },
    },
    EllCoeff {
        lam: Fq2 { c0: U256([0xf7c607fe3f839d4d, 0x2ed407851c4759bc, 0xea91f311da73327e, 0x2017052c72360f42]), c1: U256([0x68c0709980199fc3, 0x84d7d4ea38cf8a43, 0xfc9047885996c19e, 0x1795549eb0b97783]) },
        mu: Fq2 { c0: U256([0xbec0eaf46845e8cc, 0x3bc4d66fb70f7ecf, 0x9ddf274c2a9f89ea, 0x0cc6f106abfcf377]), c1: U256([0x29186237468c2698, 0x26bb1313f6ff11ce, 0x5c629ad27bb61e48, 0x2014c6623f1fb55e]) },
    },
    EllCoeff {
        lam: Fq2 { c0: U256([0x4b6134bbfd68487f, 0xc13a6386c648054e, 0xdf0506dad3f3d098, 0x26bebeb6f46c2e8c]), c1: U256([0xa94204776c6e6ba6, 0x1607951d9d0cdb28, 0x303f02dfe619752b, 0x1127d8b17ef2c064]) },
        mu: Fq2 { c0: U256([0x8b8db4e4694a696c, 0x88ca1211e34ca118, 0x0243553602481d9b, 0x1f8ef034831d0132]), c1: U256([0x785690dad89ad10c, 0x33dd23e0e3a5dfb1, 0xd690b583ace24ba0, 0x0405d0709e110c03]) },
    },
    EllCoeff {
        lam: Fq2 { c0: U256([0x2785ce4ff4e9b7af, 0xfb6234ab72cc2cef, 0x60ed5b9c207d7f31, 0x1bb17a4bc7b643ed]), c1: U256([0xb502cde7927c7530, 0x9c2060599424eb15, 0xa0e33edbbaa9de8e, 0x2b9a3a63bbf4af99]) },
        mu: Fq2 { c0: U256([0x6386e606cf274a3c, 0x6f56dc39423811cb, 0x8adcc0e471ecfe52, 0x09169a8660d14368]), c1: U256([0x890c3c8e33127931, 0x9dae6b91f616c863, 0xcc9414078a6da698, 0x0594d6a7e6b34ab2]) },
    },
    EllCoeff {
        lam: Fq2 { c0: U256([0x78049bf9141c35cf, 0x2d91f191f2d619ae, 0x717f8b10d469a1ee, 0x2c72c82fa8afe345]), c1: U256([0x3b82a2dc793c0185, 0x1bb7b759b8932122, 0x71506a0cf4adb8e5, 0x2c13b92a98651492]) },
        mu: Fq2 { c0: U256([0x89276f77f9d20942, 0x76e71ec54947ef2c, 0xb454d68685ab6b69, 0x19a938d0e78a3593]), c1: U256([0x19609b489c01c905, 0xfeac5ce6be883eb1, 0xaa06779922047f52, 0x076977a3015dc164]) },
    },
    EllCoeff {
        lam: Fq2 { c0: U256([0x8005043a46aadf2c, 0xf0c5212643a96a58, 0xa37b89d8a1784582, 0x22e9ef3f5d4b2297]), c1: U256([0x74cf6e5a58468a31, 0xc79b07e58c6f6d84, 0xeb1ce6ac75930ef1, 0x0f49839a756c7230]) },
        mu: Fq2 { c0: U256([0xa656c8e8c1f962fd, 0x08b6b23d82b84693, 0x2c1c8918ae802822, 0x14d3504b5c8d428f]), c1: U256([0x24d5619b60a3bb84, 0x3638c77a60ef4f43, 0x6d3090caefeedbc3, 0x159264c370c89fec]) },
    },
];
