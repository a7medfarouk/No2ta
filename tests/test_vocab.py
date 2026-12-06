from no2ta.vocab import BOS, EOS, PAD, UNK, CharVocab, Vocab, WordVocab, word_tokens


def test_char_vocab_round_trip():
    v = CharVocab.build(["ana ro7t", "أنا روحت"], min_count=1)
    assert v.symbols[:4] == ["<pad>", "<s>", "</s>", "<unk>"]
    ids = v.encode("ana", bos=True, eos=True)
    assert ids[0] == BOS and ids[-1] == EOS and v.decode(ids) == "ana"
    assert v.encode("z") == [UNK]                     # unseen character
    assert v.decode([v.index["a"], EOS, v.index["n"]]) == "a"   # stops at </s>
    assert v.decode([v.index["a"], PAD, PAD]) == "a"


def test_rare_characters_become_unknown():
    v = CharVocab.build(["aaab"], min_count=2)
    assert "a" in v.index and "b" not in v.index


def test_word_vocab():
    assert word_tokens("Ana 3'ala el-beit, ya 7abibi!") == ["ana", "3'ala", "el", "-", "beit", ",", "ya", "7abibi", "!"]
    v = WordVocab.build(["ana gay", "ana rayeh"], min_count=1)
    assert v.encode("ANA gay xyz") == [v.index["ana"], v.index["gay"], UNK]
    assert v.unknown_share(["ana xyz"]) == 0.5


def test_save_and_load(tmp_path):
    v = CharVocab.build(["abc"], min_count=1)
    v.save(tmp_path / "v.json")
    w = Vocab.load(tmp_path / "v.json")
    assert isinstance(w, CharVocab) and w.symbols == v.symbols
    assert Vocab.from_dict(v.to_dict()).symbols == v.symbols
