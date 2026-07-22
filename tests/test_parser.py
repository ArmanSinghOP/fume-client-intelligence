from graph.nodes import parse_conversation

def test_parse_conversation():
    with open("sample_data/day1_conversation.txt", "r", encoding="utf-8") as f:
        text = f.read()
    result = parse_conversation({"raw_conversation": text})
    assert len(result["parsed_days"]) == 8

if __name__ == "__main__":
    test_parse_conversation()
