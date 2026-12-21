// SPDX-License-Identifier: MIT OR Apache-2.0
//! Zero-dictionary cross-script Katakana ↔ ASCII consonant-skeleton homomorphism
//! and Unicode script-boundary subword tokenizer (`#![forbid(unsafe_code)]`, `std`-only).
//!
//! Projects both Japanese Katakana loanwords (`ミューテックス`, `ハッシュマップ`, `アロケータ`,
//! `バッファリーダ`) and English/code identifiers (`Mutex`, `HashMap`, `Allocator`, `BufReader`)
//! onto a shared canonical consonant skeleton (`ph:mtks`, `ph:hsmp`, `ph:rkt`, `ph:bfrd`)
//! so Japanese natural-language queries hit English documentation and source code directly
//! in L1 without translation APIs or external dictionaries.

/// Coarse Unicode script class used to split space-free Japanese + code text cleanly.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum CharScript {
    AsciiAlnum,
    Katakana,
    Hiragana,
    CjkKanji,
    OtherAlnum,
    Separator,
}

/// Classifies a single Unicode scalar value for script-boundary tokenization.
#[inline]
#[must_use]
pub fn classify_char_script(ch: char) -> CharScript {
    if ch.is_ascii_alphanumeric() {
        return CharScript::AsciiAlnum;
    }
    let u = ch as u32;
    // Full-width Katakana (excluding U+30FB middle dot '・' which acts as a word separator,
    // including U+30FC prolonged sound mark 'ー') and half-width Katakana (U+FF66..=U+FF9F).
    if (0x30A1..=0x30FA).contains(&u)
        || (0x30FC..=0x30FE).contains(&u)
        || (0xFF66..=0xFF9F).contains(&u)
    {
        return CharScript::Katakana;
    }
    if (0x3041..=0x3096).contains(&u) || (0x309D..=0x309F).contains(&u) {
        return CharScript::Hiragana;
    }
    if (0x4E00..=0x9FFF).contains(&u)
        || (0x3400..=0x4DBF).contains(&u)
        || (0xF900..=0xFAFF).contains(&u)
    {
        return CharScript::CjkKanji;
    }
    // Full-width ASCII digits/letters (Ａ-Ｚ, ａ-ｚ, ０-９).
    if (0xFF10..=0xFF19).contains(&u)
        || (0xFF21..=0xFF3A).contains(&u)
        || (0xFF41..=0xFF5A).contains(&u)
    {
        return CharScript::AsciiAlnum;
    }
    if ch.is_alphanumeric() {
        CharScript::OtherAlnum
    } else {
        CharScript::Separator
    }
}

#[inline]
fn fold_fullwidth_ascii(ch: char) -> char {
    let u = ch as u32;
    if (0xFF10..=0xFF19).contains(&u)
        || (0xFF21..=0xFF3A).contains(&u)
        || (0xFF41..=0xFF5A).contains(&u)
    {
        char::from_u32(u - 0xFEE0).unwrap_or(ch)
    } else {
        ch
    }
}

const JA_HIRAGANA_STOPWORDS: &[&str] = &[
    "ある", "いる", "から", "こと", "これ", "され", "した", "して", "する", "それ", "ため", "だけ",
    "では", "でも", "です", "とは", "どの", "ない", "など", "なる", "にて", "には", "のみ", "ます",
    "また", "まで", "もの", "より", "られ", "れる",
];

#[inline]
#[must_use]
pub fn is_japanese_hiragana_stopword(s: &str) -> bool {
    let char_count = s.chars().count();
    if char_count <= 1 {
        return true;
    }
    JA_HIRAGANA_STOPWORDS.binary_search(&s).is_ok()
}

/// Splits arbitrary multilingual / code text at whitespace, punctuation, Unicode script
/// transitions (`Katakana` ↔ `Hiragana` ↔ `CjkKanji` ↔ `AsciiAlnum`), and `camelCase` /
/// `PascalCase` boundaries.
#[must_use]
pub fn split_script_runs(text: &str) -> Vec<(String, CharScript)> {
    let mut runs: Vec<(String, CharScript)> = Vec::new();
    let mut cur = String::new();
    let mut cur_script = CharScript::Separator;

    for raw_ch in text.chars() {
        let ch = fold_fullwidth_ascii(raw_ch);
        let sc = classify_char_script(ch);
        if sc == CharScript::Separator {
            if !cur.is_empty() {
                runs.push((std::mem::take(&mut cur), cur_script));
            }
            cur_script = CharScript::Separator;
            continue;
        }
        if !cur.is_empty() && sc != cur_script {
            runs.push((std::mem::take(&mut cur), cur_script));
        }
        cur_script = sc;
        cur.push(ch);
    }
    if !cur.is_empty() {
        runs.push((cur, cur_script));
    }
    runs
}

/// Formats a consonant skeleton (`"hsmp"`) as a namespaced index key (`"ph:hsmp"`).
#[inline]
#[must_use]
pub fn phonetic_term_key(skeleton: &str) -> String {
    let mut s = String::with_capacity(3 + skeleton.len());
    s.push_str("ph:");
    s.push_str(skeleton);
    s
}

/// Normalizes half-width Katakana (including `ﾞ` dakuten and `ﾟ` handakuten combining marks)
/// into standard full-width Katakana.
#[must_use]
pub fn normalize_katakana(input: &str) -> String {
    let mut out: Vec<char> = Vec::with_capacity(input.chars().count());
    for ch in input.chars() {
        match ch {
            'ﾞ' | '\u{3099}' => {
                if let Some(last) = out.last_mut()
                    && let Some(voiced) = apply_dakuten(*last)
                {
                    *last = voiced;
                }
            }
            'ﾟ' | '\u{309A}' => {
                if let Some(last) = out.last_mut()
                    && let Some(semi) = apply_handakuten(*last)
                {
                    *last = semi;
                }
            }
            _ => out.push(halfwidth_to_fullwidth_kana(ch)),
        }
    }
    out.into_iter().collect()
}

fn halfwidth_to_fullwidth_kana(ch: char) -> char {
    match ch {
        'ｰ' => 'ー',
        'ｧ' => 'ァ',
        'ｨ' => 'ィ',
        'ｩ' => 'ゥ',
        'ｪ' => 'ェ',
        'ｫ' => 'ォ',
        'ｬ' => 'ャ',
        'ｭ' => 'ュ',
        'ｮ' => 'ョ',
        'ｯ' => 'ッ',
        'ｱ' => 'ア',
        'ｲ' => 'イ',
        'ｳ' => 'ウ',
        'ｴ' => 'エ',
        'ｵ' => 'オ',
        'ｶ' => 'カ',
        'ｷ' => 'キ',
        'ｸ' => 'ク',
        'ｹ' => 'ケ',
        'ｺ' => 'コ',
        'ｻ' => 'サ',
        'ｼ' => 'シ',
        'ｽ' => 'ス',
        'ｾ' => 'セ',
        'ｿ' => 'ソ',
        'ﾀ' => 'タ',
        'ﾁ' => 'チ',
        'ﾂ' => 'ツ',
        'ﾃ' => 'テ',
        'ﾄ' => 'ト',
        'ﾅ' => 'ナ',
        'ﾆ' => 'ニ',
        'ﾇ' => 'ヌ',
        'ﾈ' => 'ネ',
        'ﾉ' => 'ノ',
        'ﾊ' => 'ハ',
        'ﾋ' => 'ヒ',
        'ﾌ' => 'フ',
        'ﾍ' => 'ヘ',
        'ﾎ' => 'ホ',
        'ﾏ' => 'マ',
        'ﾐ' => 'ミ',
        'ﾑ' => 'ム',
        'ﾒ' => 'メ',
        'ﾓ' => 'モ',
        'ﾔ' => 'ヤ',
        'ﾕ' => 'ユ',
        'ﾖ' => 'ヨ',
        'ﾗ' => 'ラ',
        'ﾘ' => 'リ',
        'ﾙ' => 'ル',
        'ﾚ' => 'レ',
        'ﾛ' => 'ロ',
        'ﾜ' => 'ワ',
        'ｦ' => 'ヲ',
        'ﾝ' => 'ン',
        other => other,
    }
}

fn apply_dakuten(ch: char) -> Option<char> {
    Some(match ch {
        'ウ' => 'ヴ',
        'カ' => 'ガ',
        'キ' => 'ギ',
        'ク' => 'グ',
        'ケ' => 'ゲ',
        'コ' => 'ゴ',
        'サ' => 'ザ',
        'シ' => 'ジ',
        'ス' => 'ズ',
        'セ' => 'ゼ',
        'ソ' => 'ゾ',
        'タ' => 'ダ',
        'チ' => 'ヂ',
        'ツ' => 'ヅ',
        'テ' => 'デ',
        'ト' => 'ド',
        'ハ' => 'バ',
        'ヒ' => 'ビ',
        'フ' => 'ブ',
        'ヘ' => 'ベ',
        'ホ' => 'ボ',
        _ => return None,
    })
}

fn apply_handakuten(ch: char) -> Option<char> {
    Some(match ch {
        'ハ' => 'パ',
        'ヒ' => 'ピ',
        'フ' => 'プ',
        'ヘ' => 'ペ',
        'ホ' => 'ポ',
        _ => return None,
    })
}

/// Projects a Japanese Katakana token into its canonical consonant skeleton (`len >= 2`).
///
/// Examples:
/// - `"ミューテックス"` -> `Some("mtks")`
/// - `"ハッシュマップ"` -> `Some("hsmp")`
/// - `"ビーツリーマップ"` -> `Some("btrmp")`
/// - `"アロケータ"` / `"アロケーター"` -> `Some("rkt")`
/// - `"バッファリーダ"` -> `Some("bfrd")`
#[must_use]
pub fn katakana_consonant_skeleton(word: &str) -> Option<String> {
    let norm = normalize_katakana(word);
    let mut skel = String::with_capacity(norm.chars().count());

    for ch in norm.chars() {
        let mapped = match ch {
            // Pure vowels, small yōon/vowel glides, sokuon 'ッ', chōonpu 'ー', and semivowels (ヤ/ワ行).
            'ア' | 'イ' | 'ウ' | 'エ' | 'オ' | 'ァ' | 'ィ' | 'ゥ' | 'ェ' | 'ォ' | 'ャ' | 'ュ'
            | 'ョ' | 'ヮ' | 'ー' | 'ッ' | 'ヤ' | 'ユ' | 'ヨ' | 'ワ' | 'ヰ' | 'ヱ' | 'ヲ' => {
                None
            }
            'カ' | 'キ' | 'ク' | 'ケ' | 'コ' | 'ヵ' | 'ヶ' => Some('k'),
            'ガ' | 'ギ' | 'グ' | 'ゲ' | 'ゴ' => Some('g'),
            'サ' | 'シ' | 'ス' | 'セ' | 'ソ' | 'ザ' | 'ジ' | 'ズ' | 'ゼ' | 'ゾ' | 'チ' | 'ヂ'
            | 'ヅ' => Some('s'),
            'タ' | 'ツ' | 'テ' | 'ト' => Some('t'),
            'ダ' | 'デ' | 'ド' => Some('d'),
            'ナ' | 'ニ' | 'ヌ' | 'ネ' | 'ノ' | 'ン' => Some('n'),
            'ハ' | 'ヒ' | 'ヘ' | 'ホ' => Some('h'),
            'フ' => Some('f'),
            'バ' | 'ビ' | 'ブ' | 'ベ' | 'ボ' | 'ヴ' => Some('b'),
            'パ' | 'ピ' | 'プ' | 'ペ' | 'ポ' => Some('p'),
            'マ' | 'ミ' | 'ム' | 'メ' | 'モ' => Some('m'),
            'ラ' | 'リ' | 'ル' | 'レ' | 'ロ' => Some('r'),
            _ => None,
        };
        if let Some(c) = mapped
            && !skel.ends_with(c)
        {
            skel.push(c);
        }
    }

    if skel.len() >= 2 { Some(skel) } else { None }
}

#[inline]
const fn is_ascii_vowel(b: u8) -> bool {
    matches!(b, b'a' | b'e' | b'i' | b'o' | b'u' | b'y')
}

/// Projects an ASCII identifier/word into 1 (or 2 when ambiguous soft/hard `g` or
/// standard CS abbreviation like `vec` / `iter` / `alloc`) canonical consonant skeletons
/// aligned with [`katakana_consonant_skeleton`].
#[must_use]
pub fn ascii_consonant_skeletons(word: &str) -> Vec<String> {
    let clean: Vec<u8> = word
        .bytes()
        .filter(|b| b.is_ascii_alphabetic())
        .map(|b| b.to_ascii_lowercase())
        .collect();
    if clean.len() < 2 {
        return Vec::new();
    }

    let primary = encode_ascii_skeleton(&clean, false);
    let mut out = Vec::with_capacity(3);
    if primary.len() >= 2 {
        out.push(primary);
    }

    // If the word contains internal `g` before `e`/`i`/`y` (e.g. `registry`, `generic`,
    // `engine`, `digest` vs `get`, `target`), emit the palatalized `s` (`ジ`/`ジェ`) variant too.
    let has_soft_g_candidate = clean
        .windows(2)
        .any(|w| w[0] == b'g' && matches!(w[1], b'e' | b'i' | b'y'));
    if has_soft_g_candidate {
        let alt = encode_ascii_skeleton(&clean, true);
        if alt.len() >= 2 && !out.contains(&alt) {
            out.push(alt);
        }
    }

    // Bridge ubiquitous systems-programming abbreviations to their full loanword forms
    // (e.g. `Vec` <-> `ベクタ`, `iter` <-> `イテレータ`, `alloc` <-> `アロケータ`, `str` <-> `ストリング`).
    if let Some(abbrev_full) = expand_common_code_abbrev(&clean) {
        let s = abbrev_full.to_owned();
        if !out.contains(&s) {
            out.push(s);
        }
    }

    // Preserve CamelCase compound boundaries (`BitSet` -> `Bit`+`Set` -> `"btst"`,
    // `TcpHeader` -> `Tcp`+`Header` -> `"tkphdr"`) so cross-boundary false digraphs
    // (`t`+`S` != `ts`, `p`+`H` != `ph`, `c`+`H` != `ch`) do not swallow consonants.
    if word.bytes().skip(1).any(|b| b.is_ascii_uppercase()) {
        let mut camel_joined = String::new();
        let mut seg = Vec::new();
        let raw_alpha: Vec<u8> = word.bytes().filter(|b| b.is_ascii_alphabetic()).collect();
        for (i, &b) in raw_alpha.iter().enumerate() {
            let prev_lower = i > 0 && raw_alpha[i - 1].is_ascii_lowercase();
            let next_lower = raw_alpha.get(i + 1).is_some_and(u8::is_ascii_lowercase);
            if !seg.is_empty() && b.is_ascii_uppercase() && (prev_lower || next_lower) {
                let part_skel = encode_ascii_skeleton(&seg, false);
                for ch in part_skel.chars() {
                    if !camel_joined.ends_with(ch) {
                        camel_joined.push(ch);
                    }
                }
                seg.clear();
            }
            seg.push(b.to_ascii_lowercase());
        }
        if !seg.is_empty() {
            let part_skel = encode_ascii_skeleton(&seg, false);
            for ch in part_skel.chars() {
                if !camel_joined.ends_with(ch) {
                    camel_joined.push(ch);
                }
            }
        }
        if camel_joined.len() >= 2 && !out.contains(&camel_joined) {
            out.push(camel_joined);
        }
    }

    out
}

fn expand_common_code_abbrev(clean: &[u8]) -> Option<&'static str> {
    match clean {
        b"vec" => Some("bkt"),            // vector / ベクタ
        b"iter" => Some("trt"),           // iterator / イテレータ
        b"alloc" => Some("rkt"),          // allocator / アロケータ
        b"str" => Some("strng"),          // string / ストリング
        b"mut" => Some("mtbr"),           // mutable / ミュータブル
        b"ref" => Some("rfrns"),          // reference / リファレンス
        b"cfg" | b"conf" => Some("knfg"), // config / コンフィグ
        b"idx" => Some("ndks"),           // index / インデックス
        b"ctx" => Some("kntkst"),         // context / コンテキスト
        b"err" => Some("r"),              // handled by len>=2 guard when standalone
        _ => None,
    }
    .filter(|s| s.len() >= 2)
}

fn encode_ascii_skeleton(bytes: &[u8], palatalize_soft_g: bool) -> String {
    let n = bytes.len();
    let mut skel = String::with_capacity(n);
    let push_dedup = |dst: &mut String, c: char| {
        if !dst.ends_with(c) {
            dst.push(c);
        }
    };

    let mut i = 0usize;
    while i < n {
        let b = bytes[i];
        let rem = &bytes[i..];

        // Multi-character suffix / digraph rules first.
        if rem.starts_with(b"tion") || rem.starts_with(b"sion") {
            push_dedup(&mut skel, 's');
            push_dedup(&mut skel, 'n');
            i += 4;
            continue;
        }
        if rem.starts_with(b"ture") {
            push_dedup(&mut skel, 's');
            i += 4;
            continue;
        }
        if rem.starts_with(b"tch") {
            push_dedup(&mut skel, 's');
            i += 3;
            continue;
        }
        if rem.starts_with(b"dge") {
            push_dedup(&mut skel, 's');
            i += 3;
            continue;
        }
        if rem == b"ge" {
            // Word-final `-ge` (`page`, `merge`, `range`, `storage`, `package`).
            push_dedup(&mut skel, 's');
            i += 2;
            continue;
        }
        if i == 0 && (rem.starts_with(b"kn") || rem.starts_with(b"gn")) {
            push_dedup(&mut skel, 'n');
            i += 2;
            continue;
        }
        if i == 0 && rem.starts_with(b"wr") {
            push_dedup(&mut skel, 'r');
            i += 2;
            continue;
        }
        if rem.starts_with(b"ph") {
            push_dedup(&mut skel, 'f');
            i += 2;
            continue;
        }
        if rem.starts_with(b"ts") {
            // English `-ts` / `ts` maps to Katakana `ツ` (`'t'` in タ行: `hits` -> `ヒッツ`/`ヒット`,
            // `elements` -> `エレメント`, `points` -> `ポイント`, `stats` -> `スタッツ`).
            push_dedup(&mut skel, 't');
            i += 2;
            continue;
        }
        if rem.starts_with(b"sh") || rem.starts_with(b"ch") || rem.starts_with(b"th") {
            push_dedup(&mut skel, 's');
            i += 2;
            continue;
        }
        if rem.starts_with(b"ck") || rem.starts_with(b"qu") {
            push_dedup(&mut skel, 'k');
            i += 2;
            continue;
        }
        if rem.starts_with(b"wh") {
            // Semivowel glide (`while`, `wheel`).
            i += 2;
            continue;
        }
        if rem.starts_with(b"gh") {
            // Silent before `t` or at end (`right`, `high`, `through`); `g` at word start (`ghost`).
            if i == 0 {
                push_dedup(&mut skel, 'g');
            }
            i += 2;
            continue;
        }

        match b {
            b'a' | b'e' | b'i' | b'o' | b'u' | b'y' | b'w' => {}
            b'b' | b'v' => push_dedup(&mut skel, 'b'),
            b'p' => push_dedup(&mut skel, 'p'),
            b'f' => push_dedup(&mut skel, 'f'),
            b'm' => {
                // Japanese Katakana writes syllable-final nasal before `p`/`b` as `ン` (`n`),
                // e.g. `compile` -> `コンパイル`, `symbol` -> `シンボル`, `template` -> `テンプレート`.
                if i + 1 < n && matches!(bytes[i + 1], b'p' | b'b') {
                    push_dedup(&mut skel, 'n');
                } else {
                    push_dedup(&mut skel, 'm');
                }
            }
            b'n' => push_dedup(&mut skel, 'n'),
            b't' => push_dedup(&mut skel, 't'),
            b'd' => push_dedup(&mut skel, 'd'),
            b's' | b'z' | b'j' => push_dedup(&mut skel, 's'),
            b'c' => {
                if i + 1 < n && matches!(bytes[i + 1], b'e' | b'i' | b'y') {
                    push_dedup(&mut skel, 's');
                } else {
                    push_dedup(&mut skel, 'k');
                }
            }
            b'k' | b'q' => push_dedup(&mut skel, 'k'),
            b'g' => {
                if palatalize_soft_g && i + 1 < n && matches!(bytes[i + 1], b'e' | b'i' | b'y') {
                    push_dedup(&mut skel, 's');
                } else {
                    push_dedup(&mut skel, 'g');
                }
            }
            b'h' => {
                // Keep onset/prevocalic `h` (`hash`, `heap`, `header`, `host`); drop post-vowel silent `h`.
                if i + 1 < n && is_ascii_vowel(bytes[i + 1]) {
                    push_dedup(&mut skel, 'h');
                }
            }
            b'l' => push_dedup(&mut skel, 'r'),
            b'r' => {
                // Non-rhotic loanword rule: `r` becomes ラ行 (`r`) iff followed by a pronounced vowel
                // (word-final silent `-re` like `core`, `store`, `closure`, `semaphore` has no vowel).
                let next_is_pronounced_vowel = i + 1 < n
                    && is_ascii_vowel(bytes[i + 1])
                    && !(i + 2 == n && bytes[i + 1] == b'e');
                if next_is_pronounced_vowel {
                    push_dedup(&mut skel, 'r');
                }
            }
            b'x' => {
                if i == 0 {
                    push_dedup(&mut skel, 's');
                } else {
                    push_dedup(&mut skel, 'k');
                    push_dedup(&mut skel, 's');
                }
            }
            _ => {}
        }
        i += 1;
    }

    skel
}

/// Extracts `ph:<skeleton>` keys for every Katakana run in `query`, enabling
/// space-free Japanese queries (`"ハッシュマップのキャパシティ"`) to probe both
/// Section 5 (`IdentifierInverted`) and Section 4 (`SparseInverted`).
#[must_use]
pub fn extract_katakana_phonetic_keys(query: &str) -> Vec<String> {
    let mut out = Vec::new();
    for (run, sc) in split_script_runs(query) {
        if sc == CharScript::Katakana
            && let Some(skel) = katakana_consonant_skeleton(&run)
        {
            let key = phonetic_term_key(&skel);
            if !out.contains(&key) {
                out.push(key);
            }
        }
    }
    out
}

#[cfg(test)]
mod tests {
    use super::*;

    fn assert_cross_script_match(katakana: &str, english: &str) {
        let ja = katakana_consonant_skeleton(katakana)
            .unwrap_or_else(|| panic!("expected skeleton for {katakana}"));
        let en_list = ascii_consonant_skeletons(english);
        assert!(
            en_list.contains(&ja),
            "mismatch: {katakana} -> '{ja}', {english} -> {en_list:?}"
        );
    }

    #[test]
    fn katakana_and_english_identifiers_converge_without_dictionary() {
        let pairs = [
            ("ハッシュマップ", "HashMap"),
            ("ビーツリーマップ", "BTreeMap"),
            ("ミューテックス", "Mutex"),
            ("ベクタ", "Vector"),
            ("ベクタ", "Vec"),
            ("キャパシティ", "capacity"),
            ("リテイン", "retain"),
            ("イテレータ", "Iterator"),
            ("イテレータ", "iter"),
            ("アロケータ", "Allocator"),
            ("アロケーター", "alloc"),
            ("バッファリーダ", "BufReader"),
            ("スレッド", "thread"),
            ("ポインタ", "pointer"),
            ("スライス", "slice"),
            ("ストリング", "String"),
            ("ストリング", "str"),
            ("オプション", "Option"),
            ("リザルト", "Result"),
            ("フューチャ", "Future"),
            ("チャネル", "channel"),
            ("チャンネル", "channel"),
            ("コンテキスト", "Context"),
            ("コンパイル", "compile"),
            ("シンボル", "symbol"),
            ("テンプレート", "template"),
            ("ネットワーク", "network"),
            ("ウェブソケット", "WebSocket"),
            ("キャッシュ", "cache"),
            ("インデックス", "index"),
            ("ソケット", "socket"),
            ("デフォルト", "default"),
            ("レジストリ", "registry"),
            ("ジェネリック", "generic"),
            ("ターゲット", "target"),
            ("クエリ", "query"),
            ("ラッパ", "wrapper"),
            ("ライト", "write"),
            ("ロック", "lock"),
            ("スタック", "stack"),
            ("セマフォ", "semaphore"),
            ("グラフ", "graph"),
            ("ヒッツ", "hits"),
            ("エレメント", "elements"),
            ("パックサーチヒッツ", "pack_search_hits"),
        ];
        for (ja, en) in pairs {
            assert_cross_script_match(ja, en);
        }
    }

    #[test]
    fn space_free_japanese_sentence_splits_katakana_cleanly() {
        let keys = extract_katakana_phonetic_keys("ベクタのキャパシティをリテインする");
        assert_eq!(keys, vec!["ph:bkt", "ph:kpst", "ph:rtn"]);

        let halfwidth = extract_katakana_phonetic_keys("ﾊｯｼｭﾏｯﾌﾟとﾐｭｰﾃｯｸｽ");
        assert_eq!(halfwidth, vec!["ph:hsmp", "ph:mtks"]);
    }
}
