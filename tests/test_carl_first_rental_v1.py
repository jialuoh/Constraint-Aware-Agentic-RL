"""只需 Python 标准库。不需要 GPU、API 或真实模型。"""
import json,sys,unittest
from pathlib import Path
sys.path.insert(0,str(Path(__file__).resolve().parents[1]/"scripts"))
from carl_local_policy_v1 import parse_completion,canonical_messages
class PolicyTests(unittest.TestCase):
    def test_text(self):
        self.assertEqual(parse_completion("Hello"),("Hello",[],False))
    def test_call(self):
        text='<tool_call>\n{"name":"get_order_details","arguments":{"order_id":"#W1"}}\n</tool_call>'
        c,tc,bad=parse_completion(text)
        self.assertIsNone(c);self.assertFalse(bad)
        self.assertEqual(json.loads(tc[0]["function"]["arguments"]),{"order_id":"#W1"})
    def test_parallel_and_visible(self):
        text='Checking. <tool_call>{"name":"a","arguments":{}}</tool_call>\n<tool_call>{"name":"b","arguments":{}}</tool_call>'
        c,tc,bad=parse_completion(text)
        self.assertEqual(c,"Checking.");self.assertEqual(len(tc),2);self.assertFalse(bad)
    def test_malformed(self):
        for text in ['<tool_call>{"name":"a","arguments":"x"}</tool_call>','<tool_call>{bad','<tool_call>{bad}</tool_call>']:
            self.assertEqual(parse_completion(text),(text,[],True))
    def test_fixed_prompt(self):
        msgs=[{"role":"system","content":"old"},{"role":"user","content":"x"},
             {"role":"assistant","content":None,"tool_calls":[{"type":"function","id":"i","function":{"name":"a","arguments":"{}"}}]}]
        fixed=canonical_messages(msgs,{"system_prompt":"fixed"})
        self.assertEqual(fixed[0]["content"],"fixed");self.assertEqual(fixed[-1]["tool_calls"][0]["function"]["arguments"],{})
        self.assertEqual(msgs[-1]["tool_calls"][0]["function"]["arguments"],"{}")
if __name__=="__main__":unittest.main()
