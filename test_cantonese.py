import sys
import unittest
from pathlib import Path

sys.path.insert(0, str(Path(__file__).parent / "GPT_SoVITS"))

from text.cantonese import g2p, get_jyutping, text_normalize


class CantoneseTextTest(unittest.TestCase):
    def check(self, text, jyutping):
        normalized = text_normalize(text)
        self.assertEqual(" ".join(get_jyutping(normalized)), jyutping)
        phones, word2ph = g2p(normalized)
        self.assertEqual((len(word2ph), sum(word2ph)), (len(normalized), len(phones)))

    def test_keeps_characters_outside_the_basic_block(self):
        self.check("點㗎？", "dim2 gaa3 ?")
        self.check("搭𨋢上去", "daap3 lip1 soeng5 heoi3")
        self.check("二〇二七年", "ji6 ling4 ji6 cat1 nin4")

    def test_reads_the_original_traditional_characters(self):
        self.check("一隻狗", "jat1 zek3 gau2")
        self.check("幾多錢", "gei2 do1 cin2")
        self.check("只 隻只", "zi2 zek3 zi2")
        self.check("好骯髒", "hou2 hong4 zong1")

    def test_still_reads_numbers(self):
        self.check("有2隻貓，22蚊", "jau5 loeng5 zek3 maau1 , ji6 sap6 ji6 man1")
        self.check("3月2號2:30", "saam1 jyut6 ji6 hou6 ji6 dim2 bun3")

    def test_drops_unreadable_characters(self):
        self.check("好𪚥嘢A", "hou2 je5")


if __name__ == "__main__":
    unittest.main()
