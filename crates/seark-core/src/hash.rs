// Castagnoli CRC32C, BLAKE3 (unkeyed 32-byte digest), and XXH3_64 (unseeded)
// implemented purely in safe Rust std with zero external dependencies.

// ============================================================================
// CRC32C (Castagnoli, reflected polynomial 0x82F6_3B78)
// ============================================================================

const CRC32C_POLY: u32 = 0x82F6_3B78;

const CRC32C_TABLE: [u32; 256] = {
    let mut table = [0u32; 256];
    let mut i = 0usize;
    while i < 256 {
        let mut crc = i as u32;
        let mut j = 0;
        while j < 8 {
            if crc & 1 != 0 {
                crc = (crc >> 1) ^ CRC32C_POLY;
            } else {
                crc >>= 1;
            }
            j += 1;
        }
        table[i] = crc;
        i += 1;
    }
    table
};

#[must_use]
pub fn crc32c(data: &[u8]) -> u32 {
    let mut crc = 0xFFFF_FFFFu32;
    for &byte in data {
        let idx = ((crc ^ u32::from(byte)) & 0xFF) as usize;
        crc = (crc >> 8) ^ CRC32C_TABLE[idx];
    }
    !crc
}

// ============================================================================
// BLAKE3 (official specification, 32-byte unkeyed hash)
// ============================================================================

const B3_OUT_LEN: usize = 32;
const B3_BLOCK_LEN: usize = 64;
const B3_CHUNK_LEN: usize = 1024;

const B3_CHUNK_START: u32 = 1 << 0;
const B3_CHUNK_END: u32 = 1 << 1;
const B3_PARENT: u32 = 1 << 2;
const B3_ROOT: u32 = 1 << 3;

const B3_IV: [u32; 8] = [
    0x6A09_E667,
    0xBB67_AE85,
    0x3C6E_F372,
    0xA54F_F53A,
    0x510E_527F,
    0x9B05_688C,
    0x1F83_D9AB,
    0x5BE0_CD19,
];

const B3_MSG_PERM: [usize; 16] = [2, 6, 3, 10, 7, 0, 4, 13, 1, 11, 12, 5, 9, 14, 15, 8];

#[inline]
fn b3_g(state: &mut [u32; 16], a: usize, b: usize, c: usize, d: usize, mx: u32, my: u32) {
    state[a] = state[a].wrapping_add(state[b]).wrapping_add(mx);
    state[d] = (state[d] ^ state[a]).rotate_right(16);
    state[c] = state[c].wrapping_add(state[d]);
    state[b] = (state[b] ^ state[c]).rotate_right(12);
    state[a] = state[a].wrapping_add(state[b]).wrapping_add(my);
    state[d] = (state[d] ^ state[a]).rotate_right(8);
    state[c] = state[c].wrapping_add(state[d]);
    state[b] = (state[b] ^ state[c]).rotate_right(7);
}

#[inline]
fn b3_round(state: &mut [u32; 16], m: &[u32; 16]) {
    // Columns
    b3_g(state, 0, 4, 8, 12, m[0], m[1]);
    b3_g(state, 1, 5, 9, 13, m[2], m[3]);
    b3_g(state, 2, 6, 10, 14, m[4], m[5]);
    b3_g(state, 3, 7, 11, 15, m[6], m[7]);
    // Diagonals
    b3_g(state, 0, 5, 10, 15, m[8], m[9]);
    b3_g(state, 1, 6, 11, 12, m[10], m[11]);
    b3_g(state, 2, 7, 8, 13, m[12], m[13]);
    b3_g(state, 3, 4, 9, 14, m[14], m[15]);
}

#[inline]
fn b3_permute(m: &mut [u32; 16]) {
    let mut permuted = [0u32; 16];
    for i in 0..16 {
        permuted[i] = m[B3_MSG_PERM[i]];
    }
    *m = permuted;
}

fn b3_compress(
    chaining_value: &[u32; 8],
    block_words: &[u32; 16],
    counter: u64,
    block_len: u32,
    flags: u32,
) -> [u32; 16] {
    let mut state = [
        chaining_value[0],
        chaining_value[1],
        chaining_value[2],
        chaining_value[3],
        chaining_value[4],
        chaining_value[5],
        chaining_value[6],
        chaining_value[7],
        B3_IV[0],
        B3_IV[1],
        B3_IV[2],
        B3_IV[3],
        counter as u32,
        (counter >> 32) as u32,
        block_len,
        flags,
    ];
    let mut block = *block_words;

    b3_round(&mut state, &block);
    b3_permute(&mut block);
    b3_round(&mut state, &block);
    b3_permute(&mut block);
    b3_round(&mut state, &block);
    b3_permute(&mut block);
    b3_round(&mut state, &block);
    b3_permute(&mut block);
    b3_round(&mut state, &block);
    b3_permute(&mut block);
    b3_round(&mut state, &block);
    b3_permute(&mut block);
    b3_round(&mut state, &block);

    for i in 0..8 {
        state[i] ^= state[i + 8];
        state[i + 8] ^= chaining_value[i];
    }
    state
}

#[inline]
fn b3_first_8_words(compression_output: [u32; 16]) -> [u32; 8] {
    let mut out = [0u32; 8];
    out.copy_from_slice(&compression_output[..8]);
    out
}

#[inline]
fn b3_words_from_le_bytes_64(bytes: &[u8; B3_BLOCK_LEN]) -> [u32; 16] {
    let mut words = [0u32; 16];
    for (i, w) in words.iter_mut().enumerate() {
        let base = i * 4;
        *w = u32::from_le_bytes([
            bytes[base],
            bytes[base + 1],
            bytes[base + 2],
            bytes[base + 3],
        ]);
    }
    words
}

struct B3Output {
    input_chaining_value: [u32; 8],
    block_words: [u32; 16],
    counter: u64,
    block_len: u32,
    flags: u32,
}

impl B3Output {
    fn chaining_value(&self) -> [u32; 8] {
        b3_first_8_words(b3_compress(
            &self.input_chaining_value,
            &self.block_words,
            self.counter,
            self.block_len,
            self.flags,
        ))
    }

    fn root_hash_bytes(&self) -> [u8; B3_OUT_LEN] {
        let words = b3_compress(
            &self.input_chaining_value,
            &self.block_words,
            0,
            self.block_len,
            self.flags | B3_ROOT,
        );
        let mut out = [0u8; B3_OUT_LEN];
        for (i, &word) in words.iter().take(8).enumerate() {
            let le = word.to_le_bytes();
            let base = i * 4;
            out[base..base + 4].copy_from_slice(&le);
        }
        out
    }
}

struct B3ChunkState {
    chaining_value: [u32; 8],
    chunk_counter: u64,
    block: [u8; B3_BLOCK_LEN],
    block_len: u8,
    blocks_compressed: u8,
}

impl B3ChunkState {
    fn new(key_words: [u32; 8], chunk_counter: u64) -> Self {
        Self {
            chaining_value: key_words,
            chunk_counter,
            block: [0u8; B3_BLOCK_LEN],
            block_len: 0,
            blocks_compressed: 0,
        }
    }

    fn len(&self) -> usize {
        B3_BLOCK_LEN * usize::from(self.blocks_compressed) + usize::from(self.block_len)
    }

    fn start_flag(&self) -> u32 {
        if self.blocks_compressed == 0 {
            B3_CHUNK_START
        } else {
            0
        }
    }

    fn update(&mut self, mut input: &[u8]) {
        while !input.is_empty() {
            if usize::from(self.block_len) == B3_BLOCK_LEN {
                let block_words = b3_words_from_le_bytes_64(&self.block);
                self.chaining_value = b3_first_8_words(b3_compress(
                    &self.chaining_value,
                    &block_words,
                    self.chunk_counter,
                    B3_BLOCK_LEN as u32,
                    self.start_flag(),
                ));
                self.blocks_compressed += 1;
                self.block = [0u8; B3_BLOCK_LEN];
                self.block_len = 0;
            }
            let want = B3_BLOCK_LEN - usize::from(self.block_len);
            let take = want.min(input.len());
            let start = usize::from(self.block_len);
            self.block[start..start + take].copy_from_slice(&input[..take]);
            self.block_len += take as u8;
            input = &input[take..];
        }
    }

    fn output(&self) -> B3Output {
        B3Output {
            input_chaining_value: self.chaining_value,
            block_words: b3_words_from_le_bytes_64(&self.block),
            counter: self.chunk_counter,
            block_len: u32::from(self.block_len),
            flags: self.start_flag() | B3_CHUNK_END,
        }
    }
}

fn b3_parent_output(left_cv: [u32; 8], right_cv: [u32; 8], key_words: [u32; 8]) -> B3Output {
    let mut block_words = [0u32; 16];
    block_words[..8].copy_from_slice(&left_cv);
    block_words[8..].copy_from_slice(&right_cv);
    B3Output {
        input_chaining_value: key_words,
        block_words,
        counter: 0,
        block_len: B3_BLOCK_LEN as u32,
        flags: B3_PARENT,
    }
}

#[must_use]
pub fn blake3_hash(data: &[u8]) -> [u8; 32] {
    let key_words = B3_IV;
    let mut chunk_state = B3ChunkState::new(key_words, 0);
    let mut cv_stack: [[u32; 8]; 54] = [[0u32; 8]; 54];
    let mut cv_stack_len: usize = 0;

    let mut input = data;
    while !input.is_empty() {
        if chunk_state.len() == B3_CHUNK_LEN {
            let mut new_cv = chunk_state.output().chaining_value();
            let total_chunks = chunk_state.chunk_counter + 1;
            let mut t = total_chunks;
            while t & 1 == 0 {
                cv_stack_len -= 1;
                let left = cv_stack[cv_stack_len];
                new_cv = b3_parent_output(left, new_cv, key_words).chaining_value();
                t >>= 1;
            }
            cv_stack[cv_stack_len] = new_cv;
            cv_stack_len += 1;
            chunk_state = B3ChunkState::new(key_words, total_chunks);
        }

        let want = B3_CHUNK_LEN - chunk_state.len();
        let take = want.min(input.len());
        chunk_state.update(&input[..take]);
        input = &input[take..];
    }

    let mut output = chunk_state.output();
    while cv_stack_len > 0 {
        cv_stack_len -= 1;
        let left = cv_stack[cv_stack_len];
        output = b3_parent_output(left, output.chaining_value(), key_words);
    }
    output.root_hash_bytes()
}

// ============================================================================
// XXH3_64 (official unseeded specification, default 192-byte kSecret)
// ============================================================================

const XXH_SECRET_DEFAULT_SIZE: usize = 192;
const XXH_SECRET_LASTACC_START: usize = 7;
const XXH_SECRET_MERGEACCS_START: usize = 11;
const XXH_STRIPE_LEN: usize = 64;
const XXH_ACC_NB: usize = XXH_STRIPE_LEN / 8;
const XXH_SECRET_CONSUME_RATE: usize = 8;

const XXH_PRIME32_1: u32 = 0x9E37_79B1;
const XXH_PRIME32_2: u32 = 0x85EB_CA77;
const XXH_PRIME32_3: u32 = 0xC2B2_AE3D;

const XXH_PRIME64_1: u64 = 0x9E37_79B1_85EB_CA87;
const XXH_PRIME64_2: u64 = 0xC2B2_AE3D_27D4_EB4F;
const XXH_PRIME64_3: u64 = 0x1656_67B1_9E37_79F9;
const XXH_PRIME64_4: u64 = 0x85EB_CA77_C2B2_AE63;
const XXH_PRIME64_5: u64 = 0x27D4_EB2F_1656_67C5;

const XXH3_INIT_ACC: [u64; XXH_ACC_NB] = [
    XXH_PRIME32_3 as u64,
    XXH_PRIME64_1,
    XXH_PRIME64_2,
    XXH_PRIME64_3,
    XXH_PRIME64_4,
    XXH_PRIME32_2 as u64,
    XXH_PRIME64_5,
    XXH_PRIME32_1 as u64,
];

const XXH3_K_SECRET: [u8; XXH_SECRET_DEFAULT_SIZE] = [
    0xb8, 0xfe, 0x6c, 0x39, 0x23, 0xa4, 0x4b, 0xbe, 0x7c, 0x01, 0x81, 0x2c, 0xf7, 0x21, 0xad, 0x1c,
    0xde, 0xd4, 0x6d, 0xe9, 0x83, 0x90, 0x97, 0xdb, 0x72, 0x40, 0xa4, 0xa4, 0xb7, 0xb3, 0x67, 0x1f,
    0xcb, 0x79, 0xe6, 0x4e, 0xcc, 0xc0, 0xe5, 0x78, 0x82, 0x5a, 0xd0, 0x7d, 0xcc, 0xff, 0x72, 0x21,
    0xb8, 0x08, 0x46, 0x74, 0xf7, 0x43, 0x24, 0x8e, 0xe0, 0x35, 0x90, 0xe6, 0x81, 0x3a, 0x26, 0x4c,
    0x3c, 0x28, 0x52, 0xbb, 0x91, 0xc3, 0x00, 0xcb, 0x88, 0xd0, 0x65, 0x8b, 0x1b, 0x53, 0x2e, 0xa3,
    0x71, 0x64, 0x48, 0x97, 0xa2, 0x0d, 0xf9, 0x4e, 0x38, 0x19, 0xef, 0x46, 0xa9, 0xde, 0xac, 0xd8,
    0xa8, 0xfa, 0x76, 0x3f, 0xe3, 0x9c, 0x34, 0x3f, 0xf9, 0xdc, 0xbb, 0xc7, 0xc7, 0x0b, 0x4f, 0x1d,
    0x8a, 0x51, 0xe0, 0x4b, 0xcd, 0xb4, 0x59, 0x31, 0xc8, 0x9f, 0x7e, 0xc9, 0xd9, 0x78, 0x73, 0x64,
    0xea, 0xc5, 0xac, 0x83, 0x34, 0xd3, 0xeb, 0xc3, 0xc5, 0x81, 0xa0, 0xff, 0xfa, 0x13, 0x63, 0xeb,
    0x17, 0x0d, 0xdd, 0x51, 0xb7, 0xf0, 0xda, 0x49, 0xd3, 0x16, 0x55, 0x26, 0x29, 0xd4, 0x68, 0x9e,
    0x2b, 0x16, 0xbe, 0x58, 0x7d, 0x47, 0xa1, 0xfc, 0x8f, 0xf8, 0xb8, 0xd1, 0x7a, 0xd0, 0x31, 0xce,
    0x45, 0xcb, 0x3a, 0x8f, 0x95, 0x16, 0x04, 0x28, 0xaf, 0xd7, 0xfb, 0xca, 0xbb, 0x4b, 0x40, 0x7e,
];

#[inline]
fn xxh_read_le32(slice: &[u8], offset: usize) -> u32 {
    u32::from_le_bytes([
        slice[offset],
        slice[offset + 1],
        slice[offset + 2],
        slice[offset + 3],
    ])
}

#[inline]
fn xxh_read_le64(slice: &[u8], offset: usize) -> u64 {
    u64::from_le_bytes([
        slice[offset],
        slice[offset + 1],
        slice[offset + 2],
        slice[offset + 3],
        slice[offset + 4],
        slice[offset + 5],
        slice[offset + 6],
        slice[offset + 7],
    ])
}

#[inline]
fn xxh_mul128_fold64(lhs: u64, rhs: u64) -> u64 {
    let product = u128::from(lhs) * u128::from(rhs);
    (product as u64) ^ ((product >> 64) as u64)
}

#[inline]
fn xxh64_avalanche(mut h: u64) -> u64 {
    h ^= h >> 33;
    h = h.wrapping_mul(XXH_PRIME64_2);
    h ^= h >> 29;
    h = h.wrapping_mul(XXH_PRIME64_3);
    h ^= h >> 32;
    h
}

#[inline]
fn xxh3_avalanche(mut h: u64) -> u64 {
    h ^= h >> 37;
    h = h.wrapping_mul(0x1656_6791_9E37_79F9);
    h ^= h >> 32;
    h
}

#[inline]
fn xxh3_rrmxmx(mut h: u64, len: u64) -> u64 {
    h ^= h.rotate_left(49) ^ h.rotate_left(24);
    h = h.wrapping_mul(0x9FB2_1C65_1E98_DF25);
    h ^= (h >> 35).wrapping_add(len);
    h = h.wrapping_mul(0x9FB2_1C65_1E98_DF25);
    h ^ (h >> 28)
}

#[inline]
fn xxh3_mix16b(input: &[u8], secret: &[u8]) -> u64 {
    let input_lo = xxh_read_le64(input, 0);
    let input_hi = xxh_read_le64(input, 8);
    xxh_mul128_fold64(
        input_lo ^ xxh_read_le64(secret, 0),
        input_hi ^ xxh_read_le64(secret, 8),
    )
}

fn xxh3_len_1to3_64b(input: &[u8]) -> u64 {
    let len = input.len();
    let c1 = u32::from(input[0]);
    let c2 = u32::from(input[len >> 1]);
    let c3 = u32::from(input[len - 1]);
    let combined = (c1 << 16) | (c2 << 24) | c3 | ((len as u32) << 8);
    let bitflip = u64::from(xxh_read_le32(&XXH3_K_SECRET, 0) ^ xxh_read_le32(&XXH3_K_SECRET, 4));
    let keyed = u64::from(combined) ^ bitflip;
    xxh64_avalanche(keyed)
}

fn xxh3_len_4to8_64b(input: &[u8]) -> u64 {
    let len = input.len();
    let input1 = xxh_read_le32(input, 0);
    let input2 = xxh_read_le32(input, len - 4);
    let bitflip = xxh_read_le64(&XXH3_K_SECRET, 8) ^ xxh_read_le64(&XXH3_K_SECRET, 16);
    let input64 = u64::from(input2) + (u64::from(input1) << 32);
    let keyed = input64 ^ bitflip;
    xxh3_rrmxmx(keyed, len as u64)
}

fn xxh3_len_9to16_64b(input: &[u8]) -> u64 {
    let len = input.len();
    let bitflip1 = xxh_read_le64(&XXH3_K_SECRET, 24) ^ xxh_read_le64(&XXH3_K_SECRET, 32);
    let bitflip2 = xxh_read_le64(&XXH3_K_SECRET, 40) ^ xxh_read_le64(&XXH3_K_SECRET, 48);
    let input_lo = xxh_read_le64(input, 0) ^ bitflip1;
    let input_hi = xxh_read_le64(input, len - 8) ^ bitflip2;
    let acc = (len as u64)
        .wrapping_add(input_lo.swap_bytes())
        .wrapping_add(input_hi)
        .wrapping_add(xxh_mul128_fold64(input_lo, input_hi));
    xxh3_avalanche(acc)
}

fn xxh3_len_0to16_64b(input: &[u8]) -> u64 {
    let len = input.len();
    if len > 8 {
        xxh3_len_9to16_64b(input)
    } else if len >= 4 {
        xxh3_len_4to8_64b(input)
    } else if len > 0 {
        xxh3_len_1to3_64b(input)
    } else {
        xxh64_avalanche(xxh_read_le64(&XXH3_K_SECRET, 56) ^ xxh_read_le64(&XXH3_K_SECRET, 64))
    }
}

fn xxh3_len_17to128_64b(input: &[u8]) -> u64 {
    let len = input.len();
    let mut acc = (len as u64).wrapping_mul(XXH_PRIME64_1);
    if len > 32 {
        if len > 64 {
            if len > 96 {
                acc = acc.wrapping_add(xxh3_mix16b(&input[48..], &XXH3_K_SECRET[96..]));
                acc = acc.wrapping_add(xxh3_mix16b(&input[len - 64..], &XXH3_K_SECRET[112..]));
            }
            acc = acc.wrapping_add(xxh3_mix16b(&input[32..], &XXH3_K_SECRET[64..]));
            acc = acc.wrapping_add(xxh3_mix16b(&input[len - 48..], &XXH3_K_SECRET[80..]));
        }
        acc = acc.wrapping_add(xxh3_mix16b(&input[16..], &XXH3_K_SECRET[32..]));
        acc = acc.wrapping_add(xxh3_mix16b(&input[len - 32..], &XXH3_K_SECRET[48..]));
    }
    acc = acc.wrapping_add(xxh3_mix16b(&input[0..], &XXH3_K_SECRET[0..]));
    acc = acc.wrapping_add(xxh3_mix16b(&input[len - 16..], &XXH3_K_SECRET[16..]));
    xxh3_avalanche(acc)
}

fn xxh3_len_129to240_64b(input: &[u8]) -> u64 {
    const MIDSIZE_STARTOFFSET: usize = 3;
    const MIDSIZE_LASTOFFSET: usize = 17;
    const SECRET_SIZE_MIN: usize = 136;

    let len = input.len();
    let mut acc = (len as u64).wrapping_mul(XXH_PRIME64_1);
    let nb_rounds = len / 16;
    for i in 0..8 {
        acc = acc.wrapping_add(xxh3_mix16b(&input[16 * i..], &XXH3_K_SECRET[16 * i..]));
    }
    let acc_end = xxh3_mix16b(
        &input[len - 16..],
        &XXH3_K_SECRET[SECRET_SIZE_MIN - MIDSIZE_LASTOFFSET..],
    );
    acc = xxh3_avalanche(acc);
    for i in 8..nb_rounds {
        acc = acc.wrapping_add(xxh3_mix16b(
            &input[16 * i..],
            &XXH3_K_SECRET[16 * (i - 8) + MIDSIZE_STARTOFFSET..],
        ));
    }
    acc = acc.wrapping_add(acc_end);
    xxh3_avalanche(acc)
}

#[inline]
fn xxh3_accumulate_512(acc: &mut [u64; XXH_ACC_NB], input: &[u8], secret: &[u8]) {
    for i in 0..XXH_ACC_NB {
        let data_val = xxh_read_le64(input, i * 8);
        let data_key = data_val ^ xxh_read_le64(secret, i * 8);
        acc[i ^ 1] = acc[i ^ 1].wrapping_add(data_val);
        let lo = data_key & 0xFFFF_FFFF;
        let hi = data_key >> 32;
        acc[i] = acc[i].wrapping_add(lo.wrapping_mul(hi));
    }
}

#[inline]
fn xxh3_scramble_acc(acc: &mut [u64; XXH_ACC_NB], secret: &[u8]) {
    for (i, slot) in acc.iter_mut().enumerate() {
        let key64 = xxh_read_le64(secret, i * 8);
        let mut lane = *slot;
        lane ^= lane >> 47;
        lane ^= key64;
        lane = lane.wrapping_mul(u64::from(XXH_PRIME32_1));
        *slot = lane;
    }
}

fn xxh3_hash_long_64b(input: &[u8]) -> u64 {
    let secret = &XXH3_K_SECRET;
    let len = input.len();
    let nb_stripes_per_block = (secret.len() - XXH_STRIPE_LEN) / XXH_SECRET_CONSUME_RATE;
    let block_len = XXH_STRIPE_LEN * nb_stripes_per_block;
    let nb_blocks = (len - 1) / block_len;

    let mut acc = XXH3_INIT_ACC;

    for n in 0..nb_blocks {
        let block_start = n * block_len;
        for s in 0..nb_stripes_per_block {
            xxh3_accumulate_512(
                &mut acc,
                &input[block_start + s * XXH_STRIPE_LEN..],
                &secret[s * XXH_SECRET_CONSUME_RATE..],
            );
        }
        xxh3_scramble_acc(&mut acc, &secret[secret.len() - XXH_STRIPE_LEN..]);
    }

    let nb_stripes = ((len - 1) - (block_len * nb_blocks)) / XXH_STRIPE_LEN;
    let last_block_start = nb_blocks * block_len;
    for s in 0..nb_stripes {
        xxh3_accumulate_512(
            &mut acc,
            &input[last_block_start + s * XXH_STRIPE_LEN..],
            &secret[s * XXH_SECRET_CONSUME_RATE..],
        );
    }

    xxh3_accumulate_512(
        &mut acc,
        &input[len - XXH_STRIPE_LEN..],
        &secret[secret.len() - XXH_STRIPE_LEN - XXH_SECRET_LASTACC_START..],
    );

    let mut result64 = (len as u64).wrapping_mul(XXH_PRIME64_1);
    for i in 0..4 {
        let s = &secret[XXH_SECRET_MERGEACCS_START + 16 * i..];
        let a = acc[2 * i] ^ xxh_read_le64(s, 0);
        let b = acc[2 * i + 1] ^ xxh_read_le64(s, 8);
        result64 = result64.wrapping_add(xxh_mul128_fold64(a, b));
    }
    xxh3_avalanche(result64)
}

#[must_use]
pub fn xxh3_64(data: &[u8]) -> u64 {
    let len = data.len();
    if len <= 16 {
        xxh3_len_0to16_64b(data)
    } else if len <= 128 {
        xxh3_len_17to128_64b(data)
    } else if len <= 240 {
        xxh3_len_129to240_64b(data)
    } else {
        xxh3_hash_long_64b(data)
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    fn pattern(len: usize) -> Vec<u8> {
        (0..len).map(|i| (i % 251) as u8).collect()
    }

    fn hex(bytes: &[u8]) -> String {
        bytes.iter().map(|b| format!("{b:02x}")).collect()
    }

    #[test]
    fn crc32c_check_value() {
        assert_eq!(crc32c(b""), 0x0000_0000);
        assert_eq!(crc32c(b"123456789"), 0xE306_9283);
    }

    #[test]
    fn blake3_official_vectors() {
        let cases: &[(usize, &str)] = &[
            (
                0,
                "af1349b9f5f9a1a6a0404dea36dcc9499bcb25c9adc112b7cc9a93cae41f3262",
            ),
            (
                1,
                "2d3adedff11b61f14c886e35afa036736dcd87a74d27b5c1510225d0f592e213",
            ),
            (
                63,
                "e9bc37a594daad83be9470df7f7b3798297c3d834ce80ba85d6e207627b7db7b",
            ),
            (
                64,
                "4eed7141ea4a5cd4b788606bd23f46e212af9cacebacdc7d1f4c6dc7f2511b98",
            ),
            (
                65,
                "de1e5fa0be70df6d2be8fffd0e99ceaa8eb6e8c93a63f2d8d1c30ecb6b263dee",
            ),
            (
                1023,
                "10108970eeda3eb932baac1428c7a2163b0e924c9a9e25b35bba72b28f70bd11",
            ),
            (
                1024,
                "42214739f095a406f3fc83deb889744ac00df831c10daa55189b5d121c855af7",
            ),
            (
                1025,
                "d00278ae47eb27b34faecf67b4fe263f82d5412916c1ffd97c8cb7fb814b8444",
            ),
            (
                2048,
                "e776b6028c7cd22a4d0ba182a8bf62205d2ef576467e838ed6f2529b85fba24a",
            ),
            (
                4096,
                "015094013f57a5277b59d8475c0501042c0b642e531b0a1c8f58d2163229e969",
            ),
        ];
        for &(len, expected) in cases {
            let got = hex(&blake3_hash(&pattern(len)));
            assert_eq!(got, expected, "BLAKE3 mismatch for len={len}");
        }
    }

    #[test]
    fn xxh3_64_official_vectors() {
        let cases: &[(usize, u64)] = &[
            (0, 0x2d06_8005_38d3_94c2),
            (1, 0xc44b_dff4_074e_ecdb),
            (3, 0x5f42_99fc_161c_9cbb),
            (4, 0x60da_b036_a582_11f2),
            (8, 0x3a1c_2d7c_85af_88f8),
            (9, 0xe961_2598_145b_b9dc),
            (16, 0x8355_e3a6_f617_70db),
            (17, 0x9ef3_41a9_9de3_7328),
            (32, 0x3523_581f_e96e_4c05),
            (64, 0x6187_eb90_89b0_ed55),
            (128, 0x85c6_174c_7ff4_c46b),
            (129, 0xec76_42b4_31ba_3e5a),
            (240, 0x375a_384d_957f_e865),
            (241, 0x02e8_cd95_421c_6d02),
            (256, 0x44f5_d90d_acde_463a),
            (1024, 0xe5d7_8baf_a45b_2aa5),
            (2048, 0x2533_9063_db86_1586),
            (4096, 0x7135_ffa5_04f1_bc71),
        ];
        for &(len, expected) in cases {
            let got = xxh3_64(&pattern(len));
            assert_eq!(
                got, expected,
                "XXH3_64 mismatch for len={len}: got 0x{got:016x}, expected 0x{expected:016x}"
            );
        }
    }
}
