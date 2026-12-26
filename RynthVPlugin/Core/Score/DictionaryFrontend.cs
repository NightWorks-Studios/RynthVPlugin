using System.Text;

namespace RynthVPlugin.Core.Score;

/// <summary>
/// SV pronunciation dictionary frontend (exact port of score/lyrics/dictionary.rs, mandarin.rs, japanese.rs)
/// with built-in open-source Mandarin/Japanese/English fallback when user has not yet imported official clf-data.
/// </summary>
public sealed class SvDictionaryFrontend
{
    private readonly Dictionary<string, string[]> _mandarinSyllables = new(StringComparer.Ordinal);
    private readonly Dictionary<string, string[]> _mandarinWords = new(StringComparer.Ordinal);
    private readonly Dictionary<string, string[]> _japaneseRomaji = new(StringComparer.Ordinal);
    private readonly Dictionary<char, string> _kanaToRomaji = [];
    private readonly Dictionary<string, string[]> _englishWords = new(StringComparer.Ordinal);

    public bool HasOfficialClfData { get; private set; }

    public static SvDictionaryFrontend Load(string? clfDataDir)
    {
        var fe = new SvDictionaryFrontend();
        fe.LoadBuiltinFallback();

        if (!string.IsNullOrWhiteSpace(clfDataDir) && Directory.Exists(clfDataDir))
        {
            bool loadedAny = false;
            string mdDict = Path.Combine(clfDataDir, "mandarin-xsampa-dict.txt");
            if (File.Exists(mdDict))
            {
                fe.LoadPhoneTable(mdDict, fe._mandarinSyllables, stripEnglishStress: false);
                loadedAny = true;
            }
            string cedict = Path.Combine(clfDataDir, "cedict.txt");
            if (File.Exists(cedict))
            {
                fe.LoadCedict(cedict);
                loadedAny = true;
            }
            string jpDict = Path.Combine(clfDataDir, "japanese-romaji-dict.txt");
            if (File.Exists(jpDict))
            {
                fe.LoadPhoneTable(jpDict, fe._japaneseRomaji, stripEnglishStress: false);
                loadedAny = true;
            }
            foreach (string kanaFile in new[] { "japanese-hira2romaji-dict.txt", "japanese-kata2romaji-dict.txt", "japanese-sute2romaji-dict.txt" })
            {
                string kp = Path.Combine(clfDataDir, kanaFile);
                if (File.Exists(kp)) fe.LoadKanaMap(kp);
            }
            string enDict = Path.Combine(clfDataDir, "cmudict-07b.txt");
            if (File.Exists(enDict))
            {
                fe.LoadPhoneTable(enDict, fe._englishWords, stripEnglishStress: true);
                loadedAny = true;
            }
            fe.HasOfficialClfData = loadedAny;
        }
        return fe;
    }

    public string[] ResolveLyricToPhones(string lyric, string language)
    {
        string trimmed = (lyric ?? "").Trim();
        if (string.IsNullOrEmpty(trimmed) || trimmed == "R" || trimmed == "-" || trimmed == "sil")
            return ["sil"];
        if (trimmed.Equals("br", StringComparison.OrdinalIgnoreCase) || trimmed == "AP")
            return ["br"];

        // Allow direct explicit X-SAMPA / ARPAbet phones separated by spaces when prefixed with '.'
        if (trimmed.StartsWith('.'))
        {
            var explicitPhones = trimmed[1..].Split(' ', StringSplitOptions.RemoveEmptyEntries);
            return explicitPhones.Length > 0 ? explicitPhones : ["a"];
        }

        string lang = (language ?? "mandarin").ToLowerInvariant();
        if (lang.Contains("japanese") || lang == "ja" || lang == "jp")
            return ResolveJapanese(trimmed);
        if (lang.Contains("english") || lang == "en")
            return ResolveEnglish(trimmed);
        return ResolveMandarin(trimmed);
    }

    private string[] ResolveMandarin(string text)
    {
        if (_mandarinWords.TryGetValue(text, out var wordPinyin))
            return ExpandMandarinPinyinList(wordPinyin);

        // Normalize pinyin token
        string norm = NormalizePinyin(text);
        if (_mandarinSyllables.TryGetValue(norm, out var exact))
            return exact;

        // If single Han char or multi-char, greedy longest match
        if (text.Length > 1)
        {
            var acc = new List<string>();
            int pos = 0;
            while (pos < text.Length)
            {
                bool matched = false;
                for (int len = Math.Min(6, text.Length - pos); len >= 1; len--)
                {
                    string sub = text.Substring(pos, len);
                    if (_mandarinWords.TryGetValue(sub, out var py))
                    {
                        acc.AddRange(ExpandMandarinPinyinList(py));
                        pos += len;
                        matched = true;
                        break;
                    }
                }
                if (!matched) pos++;
            }
            if (acc.Count > 0) return acc.ToArray();
        }

        // Open-source fallback: simple vowel extraction so synthesis never crashes
        return ["a"];
    }

    private string[] ExpandMandarinPinyinList(string[] syllables)
    {
        var list = new List<string>(syllables.Length * 2);
        foreach (string syl in syllables)
        {
            string norm = NormalizePinyin(syl);
            if (_mandarinSyllables.TryGetValue(norm, out var phones))
                list.AddRange(phones);
        }
        return list.Count > 0 ? list.ToArray() : ["a"];
    }

    private string[] ResolveJapanese(string text)
    {
        // Convert kana to romaji if needed
        var sb = new StringBuilder();
        for (int i = 0; i < text.Length; i++)
        {
            char ch = text[i];
            if (_kanaToRomaji.TryGetValue(ch, out string? r))
                sb.Append(r);
            else if (ch is 'っ' or 'ッ')
                sb.Append(" cl ");
            else if (ch == 'ー')
            {
                if (sb.Length > 0 && "aiueo".Contains(sb[^1])) sb.Append(sb[^1]);
            }
            else
                sb.Append(char.ToLowerInvariant(ch));
        }

        string romaji = sb.ToString().Trim();
        if (_japaneseRomaji.TryGetValue(romaji, out var exact))
            return exact;

        var phones = new List<string>();
        foreach (var tok in romaji.Split([' ', '\'', '’'], StringSplitOptions.RemoveEmptyEntries))
        {
            if (tok == "cl") { phones.Add("cl"); continue; }
            if (_japaneseRomaji.TryGetValue(tok, out var p))
            {
                phones.AddRange(p);
                continue;
            }
            // Greedy longest-key romaji segmentation
            int idx = 0;
            while (idx < tok.Length)
            {
                bool found = false;
                for (int len = Math.Min(4, tok.Length - idx); len >= 1; len--)
                {
                    string sub = tok.Substring(idx, len);
                    if (_japaneseRomaji.TryGetValue(sub, out var sp))
                    {
                        phones.AddRange(sp);
                        idx += len;
                        found = true;
                        break;
                    }
                }
                if (!found) idx++;
            }
        }
        return phones.Count > 0 ? phones.ToArray() : ["a"];
    }

    private string[] ResolveEnglish(string text)
    {
        string lower = text.ToLowerInvariant();
        if (_englishWords.TryGetValue(lower, out var exact))
            return exact;
        return ["aa"];
    }

    private static string NormalizePinyin(string raw)
    {
        var sb = new StringBuilder(raw.Length);
        foreach (char c in raw.ToLowerInvariant())
        {
            char m = c switch
            {
                'ā' or 'á' or 'ǎ' or 'à' => 'a',
                'ē' or 'é' or 'ě' or 'è' => 'e',
                'ī' or 'í' or 'ǐ' or 'ì' => 'i',
                'ō' or 'ó' or 'ǒ' or 'ò' => 'o',
                'ū' or 'ú' or 'ǔ' or 'ù' => 'u',
                'ü' or 'ǖ' or 'ǘ' or 'ǚ' or 'ǜ' => 'v',
                _ => c
            };
            if (m is >= 'a' and <= 'z') sb.Append(m);
        }
        return sb.ToString().Replace("u:", "v");
    }

    private void LoadPhoneTable(string path, Dictionary<string, string[]> target, bool stripEnglishStress)
    {
        foreach (string rawLine in File.ReadLines(path, Encoding.UTF8))
        {
            string line = rawLine.TrimStart('\uFEFF').Trim();
            if (line.Length == 0 || line[0] == '#' || line[0] == ';') continue;
            var parts = line.Split((char[]?)null, StringSplitOptions.RemoveEmptyEntries);
            if (parts.Length < 2) continue;
            string key = parts[0].ToLowerInvariant();
            if (stripEnglishStress)
            {
                int paren = key.IndexOf('(');
                if (paren > 0) key = key[..paren];
            }
            var phones = new string[parts.Length - 1];
            for (int i = 1; i < parts.Length; i++)
            {
                string p = parts[i];
                if (stripEnglishStress)
                {
                    p = p.TrimEnd('0', '1', '2').ToLowerInvariant();
                }
                phones[i - 1] = p;
            }
            target.TryAdd(key, phones);
        }
    }

    private void LoadCedict(string path)
    {
        foreach (string rawLine in File.ReadLines(path, Encoding.UTF8))
        {
            string line = rawLine.TrimStart('\uFEFF').Trim();
            if (line.Length == 0 || line[0] == '#') continue;
            int lb = line.IndexOf('[');
            int rb = line.IndexOf(']');
            if (lb < 0 || rb <= lb) continue;
            var keys = line[..lb].Split((char[]?)null, StringSplitOptions.RemoveEmptyEntries);
            var readings = line[(lb + 1)..rb].Split((char[]?)null, StringSplitOptions.RemoveEmptyEntries);
            if (keys.Length == 0 || readings.Length == 0) continue;
            foreach (string k in keys)
                _mandarinWords.TryAdd(k, readings);
        }
    }

    private void LoadKanaMap(string path)
    {
        foreach (string rawLine in File.ReadLines(path, Encoding.UTF8))
        {
            string line = rawLine.TrimStart('\uFEFF').Trim();
            if (line.Length == 0 || line[0] == '#') continue;
            var parts = line.Split((char[]?)null, StringSplitOptions.RemoveEmptyEntries);
            if (parts.Length >= 2 && parts[0].Length == 1)
                _kanaToRomaji[parts[0][0]] = parts[1].ToLowerInvariant();
        }
    }

    private void LoadBuiltinFallback()
    {
        // Minimal built-in Mandarin X-SAMPA syllables & basic Japanese romaji/kana so synthesis works out-of-the-box
        var md = new (string k, string[] p)[]
        {
            ("a", ["a"]), ("o", ["o"]), ("e", ["7"]), ("i", ["i"]), ("u", ["u"]), ("v", ["y"]),
            ("ni", ["n", "i"]), ("hao", ["x", "AU"]), ("wo", ["w", "o"]), ("ai", ["aI"]),
            ("la", ["l", "a"]), ("ma", ["m", "a"]), ("ba", ["p", "a"]), ("da", ["t", "a"]),
            ("ta", ["t_h", "a"]), ("na", ["n", "a"]), ("ga", ["k", "a"]), ("ka", ["k_h", "a"]),
            ("ha", ["x", "a"]), ("shi", ["s`", "i`"]), ("de", ["t", "7"]), ("shi", ["s`", "i`"]),
            ("tian", ["t_h", "j", "E", "n"]), ("kong", ["k_h", "U", "N"]), ("feng", ["f", "@", "N"]),
            ("hua", ["x", "w", "a"]), ("yue", ["y", "E"]), ("xing", ["s\\", "i", "N"])
        };
        foreach (var (k, p) in md) _mandarinSyllables[k] = p;

        var jp = new (string k, string[] p)[]
        {
            ("a", ["a"]), ("i", ["i"]), ("u", ["u"]), ("e", ["e"]), ("o", ["o"]),
            ("ka", ["k", "a"]), ("ki", ["k", "i"]), ("ku", ["k", "u"]), ("ke", ["k", "e"]), ("ko", ["k", "o"]),
            ("sa", ["s", "a"]), ("shi", ["sh", "i"]), ("su", ["s", "u"]), ("se", ["s", "e"]), ("so", ["s", "o"]),
            ("ta", ["t", "a"]), ("chi", ["ch", "i"]), ("tsu", ["ts", "u"]), ("te", ["t", "e"]), ("to", ["t", "o"]),
            ("na", ["n", "a"]), ("ni", ["n", "i"]), ("nu", ["n", "u"]), ("ne", ["n", "e"]), ("no", ["n", "o"]),
            ("ha", ["h", "a"]), ("hi", ["h", "i"]), ("fu", ["f", "u"]), ("he", ["h", "e"]), ("ho", ["h", "o"]),
            ("ma", ["m", "a"]), ("mi", ["m", "i"]), ("mu", ["m", "u"]), ("me", ["m", "e"]), ("mo", ["m", "o"]),
            ("ya", ["y", "a"]), ("yu", ["y", "u"]), ("yo", ["y", "o"]),
            ("ra", ["r", "a"]), ("ri", ["r", "i"]), ("ru", ["r", "u"]), ("re", ["r", "e"]), ("ro", ["r", "o"]),
            ("wa", ["w", "a"]), ("wo", ["o"]), ("n", ["N"])
        };
        foreach (var (k, p) in jp) _japaneseRomaji[k] = p;

        // Basic Hiragana fallback
        string hira = "あいうえおかきくけこさしすせそたちつてとなにぬねのはひふへほまみむめもやゆよらりるれろわをん";
        string[] hiraRom = ["a","i","u","e","o","ka","ki","ku","ke","ko","sa","shi","su","se","so","ta","chi","tsu","te","to",
            "na","ni","nu","ne","no","ha","hi","fu","he","ho","ma","mi","mu","me","mo","ya","yu","yo","ra","ri","ru","re","ro","wa","wo","n"];
        for (int i = 0; i < hira.Length; i++) _kanaToRomaji[hira[i]] = hiraRom[i];
    }
}
