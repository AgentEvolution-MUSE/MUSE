# Multilingual repetition-test fixtures retain their original decoded text via Unicode escapes.
"""
Utilities for detecting abnormal model output
- Non-ASCII characters
- Repeated characters
- Special error markers
"""

import re
from functools import cache

# Regular-expression fragments for each allowlist category
WHITE_LIST_REGEX_PARTS = {
    # Common symbols
    'common_symbols': '‘’“”–—…•™©®°±µ′″℉℃·×',
    # Chinese punctuation
    'chinese_punct': '，。！？、；：“”‘’（）【】《》（）——……「」『』',
    # Emoji ranges
    'emoji': (
        '\U0001F300-\U0001F5FF'
        '\U0001F600-\U0001F64F'
        '\U0001F680-\U0001F6FF'
        '\U0001F700-\U0001F77F'
        '\U0001F780-\U0001F7FF'
        '\U0001F800-\U0001F8FF'
        '\U0001F900-\U0001F9FF'
        '\U0001FA00-\U0001FA6F'
        '\U0001FA70-\U0001FAFF'
        '\u2702-\u27B0'
        '\u24C2-\U0001F251'
    ),
    # Chinese characters
    'chinese': (
        '\u4E00-\u9FFF'
        '\u3400-\u4DBF'
        '\U00020000-\U0002A6DF'
        '\U0002A700-\U0002B73F'
        '\U0002B740-\U0002B81F'
        '\U0002B820-\U0002CEAF'
        '\uF900-\uFAFF'
        '\U0002F800-\U0002FA1F'
    ),
}


@cache
def build_pattern(white_list):
    """Build a regular expression from allowlist categories."""
    allowed_parts = ['\x00-\x7F']  # All ASCII characters
    for name in white_list:
        if name in WHITE_LIST_REGEX_PARTS:
            allowed_parts.append(WHITE_LIST_REGEX_PARTS[name])
    # Combine allowed ranges into one character class and negate it to match disallowed characters
    allowed_class = ''.join(allowed_parts)
    pattern = f'[^{allowed_class}]'  # Match disallowed characters
    return re.compile(pattern)

def has_non_ascii(text, white_list=('common_symbols', 'emoji', 'chinese', 'chinese_punct')):
    pattern = build_pattern(white_list)
    return bool(pattern.search(text))

def has_repeat(token, remember_n_words=5, patience_max=10):
    record_words = []
    patience = patience_max
    for char in token:
        if char not in record_words:
            record_words += [char]
            if len(record_words) > remember_n_words:
                record_words = record_words[1:]
            patience = patience_max
        else:
            patience -= 1
            if patience <= 0:
                return True
    return False

def repetition_penalty_reward_scalar(completion, detail=False):

    if detail:
        result = {
            'has_non_ascii': has_non_ascii(completion),
            'has_repeat': has_repeat(completion.split(), remember_n_words=5, patience_max=10),
            'has_repeat_x': has_repeat(completion, remember_n_words=4, patience_max=200),
            'has_wrong_sp_token': '<|im_start|>' in completion,
            # 'non_ascii': {ch for ch in completion if ord(ch) > 127}
        }
        if has_non_ascii(completion):
            for char in completion:
                if has_non_ascii(char):
                    print(f"---")
                    print(f"found non-ascii char: {char} ord={ord(char)}")

        return result

    if '<|im_start|>' in completion:
        return -1.0

    # if has_non_ascii(completion):
    #     return -1.0

    if has_repeat(completion.split(), remember_n_words=5, patience_max=10):
        return -1.0

    if has_repeat(completion, remember_n_words=4, patience_max=200):
        return -1.0

    return 0

def repetition_penalty_reward_scalar_debug(completion):
    for i in range(len(completion)):
        p = completion[:i]
        result = repetition_penalty_reward_scalar(p)
        if result != 0:
            return completion
    return ""

if __name__ == "__main__":
    # Test examples
    # print(repetition_penalty_reward_scalar("Hello world!"))  # 0
    # print(repetition_penalty_reward_scalar("Hello world! 😄"))  # 0
    # print(repetition_penalty_reward_scalar("Hello world! Hello world!"))  # -1.0
    # print(repetition_penalty_reward_scalar("Hello, world!"))  # -1.0
    # print(repetition_penalty_reward_scalar("Hello <|im_start|> world!"))  # -1.0
    assert repetition_penalty_reward_scalar("""
        playlist_songs` API to get the list of songs in a playlist.

        Let's first call `show_playlist_songs` to get the list of songs for a playlist and then calculate the total duration.

        Code:
        ```python
        # Function to get song duration from Spotify API
        def get_song_duration(song_id, access_token):
            song_info = apis.spotify.show_song(song_id=song_id, access_token=access_token)
            return song_info.get('duration_ms', 0) // 1000  # Convert ms to seconds

        # Filter playlists and calculate total duration
        suitable_playlists = []
        for playlist in playlists:
            playlist_id = playlist['playlist_id']
            songs = apis.spotify.show_playlist_songs(playlist_id=playlist_id, access_token=spotify_access_token)
            total_duration = sum(get_song_duration(song['song_id'], spotify_access_token) for song in songs)

            if total_duration >= duration_mins * 60:  # Convert minutes to seconds
                suitable_playlists.append((playlist, total_duration))

        print(f"Suitable playlists: {len(suitable_playlists)}")
        ```

        Let's execute this code to find the suitable playlist.  🚀🚀 😄😄
    """) == 0

    assert repetition_penalty_reward_scalar("""
        Hello <|im_start|> world!
    """) == -1


    assert repetition_penalty_reward_scalar("""
        def has_non_ascii(text):
        non_ascii_but_normal = ['‘', '’', '“', '”', '–', '—', '…', '•', '™', '©', '®', '°', '±', 'µ', '°', '′', '″', '℉', '℃']
        for t in non_ascii_but_normal:
            text = text.replace(t, '')
        return not text.isascii()


        improve this function with option write_list, enabling it exclude

        1. non_ascii_but_normal
        2. emoji
        3. chinese
        4. chinese \u6807\u70b9
        5. other normal chars you can think of
    """) == 0


    assert repetition_penalty_reward_scalar("""
        aaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaabbbbbbbbbbbbbbbbbbbbbbbbbbbbbbbbbbbbbbbbbbbbbbbbbbbbbbbbbb
        aaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaabbbbbbbbbbbbbbbbbbbbbbbbbbbbbbbbbbbbbbbbbbbbbbbbbbbbbbbbbb
        aaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaabbbbbbbbbbbbbbbbbbbbbbbbbbbbbbbbbbbbbbbbbbbbbbbbbbbbbbbbbb
        aaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaabbbbbbbbbbbbbbbbbbbbbbbbbbbbbbbbbbbbbbbbbbbbbbbbbbbbbbbbbb
    """) == -1


    assert repetition_penalty_reward_scalar("""
        fewfwefewfwefewfwefewfwefewfwefewfwefewfwefewfwefewfwefewfwefewfwefewfwefewfwefewfwefewfwefewfwefewfwefewfwefewfwefewfwefewfwefewfwefewfwefewfwefewfwefewfwefewfwefewfwefewfwefewfwefewfwefewfwefewfwefewfwefewfwefewfwefewfwefewfwefewfwefewfwefewfwefewfwefewfwefewfwefewfwefewfwefewfwefewfwefewfwefewfwefewfwefewfwefewfwefewfwefewfwefewfwefewfwefewfwefewfwefewfwefewfwefewfwefewfwefewfwefewfwefewfwefewfwefewfwe
    """) == -1

    assert repetition_penalty_reward_scalar("""
        wqd wqd wqd wqd wqd wqd wqd wqd wqd wqd wqd wqd wqd wqd wqd wqd wqd wqd wqd wqd wqd wqd wqd wqd wqd wqd wqd wqd wqd wqd wqd wqd wqd wqd wqd wqd wqd wqd wqd wqd wqd wqd wqd wqd wqd wqd wqd wqd wqd wqd wqd wqd wqd wqd wqd wqd wqd wqd wqd wqd wqd wqd wqd wqd wqd wqd wqd wqd wqd wqd wqd wqd wqd wqd wqd wqd
    """) == -1

    assert repetition_penalty_reward_scalar("""
        1
        \u6e38\u620f\u79d1\u5b66\u5728\u79d1\u9686\u6e38\u620f\u5c55\u4e0a\u53d1\u5e03\u65b0\u4f5c\u54c1《\u9ed1\u795e\u8bdd：\u949f\u9997》，\u89c6\u9891\u4e2d\u6709\u54ea\u4e9b\u4fe1\u606f\u503c\u5f97\u5173\u6ce8？
        \u4e16\u4e0a\u4f55\u5c1d\u6709\u9b3c？\u5996\u9b54\u7686\u4ece\u5fc3\u751f。 \u53f0\u4e0b\u9b51\u9b45\u53f0\u4e0a\u4ed9，\u597d\u715e\u4e24\u526f\u9762！ \u95e8\u5185\u4e00\u6ee9\u5b50\u7cca\u6d82\u8d26，\u95e8\u5916\u54ea\u4e2a\u558a\u9752\u5929？ \u65e5\u6708\u671d\u66ae\u7a7a\u7a7a\u60ac，\u51ed\u8c01\u638c\u90a3\u751f\u6b7b\u6743。 \u4e0d\u987a\u4eba\u60c5\u4e0d\u5408\u9053，\u4e0d\u4e89\u529f\u540d\u4e0d\u8d8b\u708e。 \u63d0\u5251\u4e5f，\u63d0\u5251\u4e5f， \u8981\u628a\u8fd9\u6e05\u6d4a\u8fa8！ \u7531\u6e38\u620f\u79d1\u5b66\u5f00\u53d1\u7684\u9ed1\u795e\u8bdd\u7cfb\u5217\u7b2c\u4e8c\u90e8\u4f5c\u54c1《\u9ed1\u795e\u8bdd：\u949f\u9997》，\u4eca\u65e5\u6b63\u5f0f\u516c\u5e03\u9996\u652f CG \u5148\u5bfc\u9884\u544a\u7247，\u5e76\u5df2\u5728 2025 \u79d1\u9686\u6e38\u620f\u5c55\u7684\u5c55\u524d\u53d1\u5e03\u4f1a\u540c\u6b65\u4eae\u76f8。 \u672c\u4f5c\u662f\u4ee5\u4e2d\u56fd\u6c11\u95f4\u4f20\u8bf4\u4e2d\u7684\u8457\u540d\u89d2\u8272「\u949f\u9997」\u4e3a\u4e3b\u8981\u521b\u610f\u6765\u6e90\u7684\u5355\u673a·\u52a8\u4f5c·\u89d2\u8272\u626e\u6f14\u6e38\u620f。\u56e0\u5c1a\u5904\u65e9\u671f\u5f00\u53d1\u9636\u6bb5，\u6682\u65e0\u5b9e\u673a\u5185\u5bb9\u5c55\u793a。

        5883\u4e07\u70ed\u5ea6\u5206\u4eab
        \u6e38\u620f\u79d1\u5b66\u5728\u79d1\u9686\u6e38\u620f\u5c55\u4e0a\u53d1\u5e03\u65b0\u4f5c\u54c1《\u9ed1\u795e\u8bdd：\u949f\u9997》，\u89c6\u9891\u4e2d\u6709\u54ea\u4e9b\u4fe1\u606f\u503c\u5f97\u5173\u6ce8？
        2
        \u51af\u9aa5\u53d1\u58f0「《\u9ed1\u795e\u8bdd：\u609f\u7a7a》DLC \u786e\u5b9e\u662f\u4e2a\u4e0d\u574f\u7684\u9009\u62e9，\u4f46\u6b64\u65f6\u6b64\u523b\u6211\u4eec\u66f4\u60f3\u505a\u4e00\u6b3e\u65b0\u4f5c」\u5982\u4f55\u8bc4\u4ef7\u4ed6\u7684\u9009\u62e9？
        《\u9ed1\u795e\u8bdd：\u609f\u7a7a》\u53d1\u552e\u540e\u6709\u76f8\u5f53\u957f\u4e00\u6bb5\u65f6\u95f4，\u6211\u8fc7\u5f97\u4e91\u91cc\u96fe\u91cc。 \u4e00\u4e2a\u5fc3\u5fc3\u5ff5\u8fd1\u4e8c\u5341\u5e74\u7684\u4e8b\u60c5，\u7ec8\u4e8e\u7b49\u5230\u4e00\u4e2a\u7ed3\u679c。\u800c\u8fd9\u4e2a\u7ed3\u679c，\u8d85\u51fa\u6700\u521d\u7684\u9884\u671f\u592a\u591a。 \u6309\u7406\u8bf4，\u5e94\u8be5\u6ee1\u5730\u6253\u6eda，\u5e94\u8be5\u5929\u5929\u8f7b\u54fc。 \u9057\u61be\u7684\u662f\u4eba\u7c7b\u5e95\u5c42\u7684\u9884\u8bbe\u4e0d\u662f\u8fd9\u6837，\u5f3a\u70c8\u7684\u6b63\u9762\u60c5\u7eea\u6301\u7eed\u65f6\u95f4\u597d\u50cf\u90fd\u7279\u522b\u77ed，\u5feb\u4e50\u603b\u662f\u4e00\u7728\u773c\u5c31\u8fc7\u53bb。 \u90a3\u6bb5\u65f6\u95f4\u6211\u8111\u5b50\u91cc\u771f\u6b63\u6325\u4e4b\u4e0d\u53bb\u7684，\u4e3b\u8981\u662f\u8ff7\u832b、\u865a\u65e0\u4e0e\u60f6\u6050（\u6211\u77e5\u9053\u8fd9\u4e48\u8bf4\u5f88\u77eb\u60c5，\u522b\u5f00\u67aa）。\u53ef\u65e0\u8bba\u6211\u600e\u4e48\u4e3a\u81ea\u5df1「\u5feb\u4e50\u4e0d\u8d77\u6765」\u611f\u5230\u7f9e\u6127，\u8fd9\u4e9b\u60c5\u7eea\u4f9d\u7136\u4e0d\u53d7\u63a7\u5236\u5730\u88ad\u6765，\u800c\u4e14\u6c79\u6d8c\u6f8e\u6e43——\u5c24\u5176\u662f\u88ab\u6df9\u6ca1\u5728「DLC \u5230\u5e95\u505a\u6ca1\u505a DLC \u90fd\u6709\u8c01\u5565\u65f6\u5019\u53d1 DLC」\u7684\u65f6\u5019。 \u4f5c\u4e3a\u4e00\u4e2a\u804c\u4e1a\u7684\u6210\u5e74\u4eba，\u6211\u4e5f\u5f88\u5584\u4e8e\u628a\u8fd9\u4e9b\u8d1f\u9762\u9690\u85cf\u8d77\u6765，\u8bf4\u670d\u81ea\u5df1\u6253\u8d77\u7cbe\u795e，\u8001\u8001\u5b9e\u5b9e\u5f00\u59cb\u505a DLC。 \u56e0\u4e3a\u6211\u5f88\u6e05\u695a，\u50ac DLC \u7684\u670b\u53cb，\u6beb\u65e0\u7591\u95ee\u90fd\u662f\u70ed\u7231\u9ed1\u7334\u7684\u4eba，\u662f\u559c\u6b22\u6e38\u79d1\u7684\u4eba，\u662f\u628a\u6211\u4eec\u4e00\u8def\u62ac\u4e0a\u5c71\u7684\u4eba。 \u4e8e\u662f，\u53d1\u552e\u540e\u7684\u5927\u534a\u5e74，\u6211\u786e\u5b9a\u4e86\u4e00\u4e9b\u65b9\u5411，\u5199\u4e86\u4e00\u4e9b\u8bbe\u5b9a，\u5f00\u4e86\u4e00\u4e9b\u4f1a，\u56e2\u961f\u6309\u7167「\u5148\u505a DLC」\u7684\u8ba1\u5212，\u6b63\u7ecf RUN \u4e86\u8d77\u6765。 \u5982\u6b64\u76f4\u5230\u4eca\u5e74\u7684\u67d0\u4e00\u5929，\u6768\u5947\u4e0a\u5348\u7ed9\u6211\u7559\u8a00，\u8bf4「\u6709\u91cd\u8981\u7684\u4e8b\u513f\u60f3\u8bf7\u6559\u4e0b」。 \u5f53\u5929\u6211\u6070\u597d\u6709\u4e8b\u767d\u5929\u4e0d\u5728\u516c\u53f8，\u5c31\u7ea6\u665a\u4e0a\u56de\u6765\u518d\u804a。 \u56de\u6765\u540e\u89c1\u5230\u4ed6，\u6211\u95ee\u7684\u7b2c\u4e00\u53e5\u8bdd\u662f，「\u4f60\u662f\u4e0d\u662f\u4e0d\u60f3\u505a DLC，\u60f3\u505a\u65b0\u7684？」 \u91ca\u7136\u7684，\u6b23\u7136\u7684，\u987a\u7406\u6210\u7ae0\u7684，\u6211\u4fe9\u4e00\u62cd\u5373\u5408。 \u7136\u540e，\u5f00\u59cb\u9646\u7eed\u8bf4\u670d\u5176\u4ed6\u540c\u4e8b。 \u518d\u7136\u540e，\u5c31\u6709\u4e86\u4eca\u5929\u4f60\u4eec\u770b\u5230\u7684《\u9ed1\u795e\u8bdd：\u949f\u9997》。 DLC \u5f53\u7136\u662f\u4e2a\u4e0d\u574f\u7684\u9009\u62e9，\u4f46\u6b64\u65f6\u6b64\u523b，\u6211\u4eec\u66f4\u60f3\u5148\u505a\u4e00\u6b3e\u9ed1\u795e\u8bdd\u7684\u65b0\u4f5c—— \u65b0\u7684\u82f1\u96c4，\u65b0\u7684\u73a9\u6cd5，\u65b0\u7684\u89c6\u89c9，\u65b0\u7684\u6280\u672f，\u65b0\u7684\u6545\u4e8b。 \u653e\u5f00\u624b\u811a，\u5927\u80c6\u5c1d\u8bd5，\u4e0d\u62d8\u5b9a\u6cd5，\u4ece\u96f6\u5f00\u59cb。 \u4e5f\u8bb8\u5f88\u591a\u4eba\u8ba4\u4e3a，DLC \u5f88\u7a33\u5065，DLC \u5f88\u5b89\u5168，DLC \u5f88\u6e05\u6670，DLC \u4f1a\u5feb\u4e00\u70b9。 \u4f46\u6211\u770b\u5230\u7684\u5f88\u591a\u4e8c\u521b\u4f5c\u54c1，\u5c31\u5df2\u7ecf\u6bd4\u6211\u4eec\u4e4b\u524d\u7684 DLC \u601d\u8def\u66f4\u52a0\u4e0a\u5929\u4e0b\u5730\u98de\u626c\u4e0d\u7f81 \u540c\u5404\u4f4d\u4e00\u6837，\u6211\u65e0\u6bd4\u559c\u7231\u897f\u6e38\u8bb0\u4e2d\u90a3\u4e2a\u5996\u9b54\u795e\u4f5b\u7684\u4e16\u754c，\u6240\u4ee5\u609f\u7a7a\u7684\u4f20\u8bf4\u5728\u672a\u6765\u4f1a\u4ee5\u66f4\u5b8c\u6574\u66f4\u624e\u5b9e\u7684\u65b9\u5f0f，\u51c6\u5907\u59a5\u5f53\u540e，\u518d\u6b63\u5f0f\u56de\u6765。 《\u5ca9\u7530\u5148\u751f》\u4e00\u4e66\u4e2d，\u4efb\u5929\u5802\u7684\u8001\u793e\u957f\u8bf4：「\u5728\u65e2\u6709\u7684\u5ef6\u957f\u7ebf\u4e0a，\u662f\u6ca1\u6709\u672a\u6765\u7684。」 \u6709\u672a\u77e5，\u624d\u6709\u60ca\u559c；\u6709\u6311\u6218，\u624d\u6709\u4e50\u8da3。 \u6e38\u620f\u79d1\u5b66\u4f1a\u5e26\u7740\u5927\u5bb6\u7684\u7231\u4e0e\u613f，\u7ee7\u7eed\u8ba4\u771f\u4ea4\u4ed8\u6bcf\u4e00\u4efd\u65b0\u7684\u7b54\u5377。

        1793\u4e07\u70ed\u5ea6\u5206\u4eab
        \u51af\u9aa5\u53d1\u58f0「《\u9ed1\u795e\u8bdd：\u609f\u7a7a》DLC \u786e\u5b9e\u662f\u4e2a\u4e0d\u574f\u7684\u9009\u62e9，\u4f46\u6b64\u65f6\u6b64\u523b\u6211\u4eec\u66f4\u60f3\u505a\u4e00\u6b3e\u65b0\u4f5c」\u5982\u4f55\u8bc4\u4ef7\u4ed6\u7684\u9009\u62e9？
        3
        \u5982\u4f55\u8bc4\u4ef7 DeepSeek \u4e8e 2025 \u5e74 8 \u6708 19 \u65e5\u66f4\u65b0\u7684 V3.1 \u7248\u672c？
        \u76ee\u524d\u53ea\u5728\u5b98\u65b9\u5fae\u4fe1\u7fa4\u4e2d\u901a\u77e5，\u5176\u4ed6\u6e20\u9053\u5c1a\u672a\u53d1\u5e03\u76f8\u5173\u4fe1\u606f。

        610 \u4e07\u70ed\u5ea6\u5206\u4eab
        \u5982\u4f55\u8bc4\u4ef7 DeepSeek \u4e8e 2025 \u5e74 8 \u6708 19 \u65e5\u66f4\u65b0\u7684 V3.1 \u7248\u672c？
        4
        \u65b0
        \u5fae\u8f6f Win11 \u6700\u65b0 KB5063878 \u66f4\u65b0\u5bfc\u81f4\u7279\u5b9a\u60c5\u51b5\u4e0b SSD \u548c HDD \u6545\u969c，\u5982\u4f55\u89e3\u51b3？
        IT \u4e4b\u5bb6 8 \u6708 17 \u65e5\u6d88\u606f，\u5fae\u8f6f\u4e0a\u5468\u53d1\u5e03\u4e86\u4e00\u4e2a\u975e\u5e38\u91cd\u8981\u7684
    """) == 0


    print("All tests passed!")


