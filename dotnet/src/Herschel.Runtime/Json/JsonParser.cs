using System;
using System.Collections.Generic;
using System.Globalization;
using System.Text;

namespace Herschel.Runtime.Json
{
    /// <summary>
    /// A strict RFC 8259 parser: no comments, no trailing commas, no NaN or Infinity, no duplicate
    /// object members. Part of the runtime so it behaves the same on every .NET target.
    /// </summary>
    internal sealed class JsonParser
    {
        private const int MaxDepth = 64;
        private readonly string _s;
        private int _i;

        private JsonParser(string s) => _s = s;

        /// <summary>Parse one JSON text; throws <see cref="FormatException"/> on any error.</summary>
        public static JsonValue Parse(string text)
        {
            var p = new JsonParser(text);
            p.SkipWhitespace();
            var v = p.ParseValue(0);
            p.SkipWhitespace();
            if (p._i != p._s.Length)
            {
                throw p.Error("unexpected text after the JSON value");
            }

            return v;
        }

        private FormatException Error(string what) =>
            new FormatException($"Invalid JSON at character {_i}: {what}.");

        private void SkipWhitespace()
        {
            while (_i < _s.Length)
            {
                char c = _s[_i];
                if (c == ' ' || c == '\t' || c == '\n' || c == '\r')
                {
                    _i++;
                }
                else
                {
                    break;
                }
            }
        }

        private JsonValue ParseValue(int depth)
        {
            if (depth > MaxDepth)
            {
                throw Error("nesting too deep");
            }

            if (_i >= _s.Length)
            {
                throw Error("unexpected end");
            }

            char c = _s[_i];
            switch (c)
            {
                case '{':
                    return ParseObject(depth);
                case '[':
                    return ParseArray(depth);
                case '"':
                    return JsonValue.FromString(ParseString());
                case 't':
                    Expect("true");
                    return JsonValue.True;
                case 'f':
                    Expect("false");
                    return JsonValue.False;
                case 'n':
                    Expect("null");
                    return JsonValue.Null;
                default:
                    if (c == '-' || (c >= '0' && c <= '9'))
                    {
                        return ParseNumber();
                    }

                    throw Error($"unexpected character '{c}'");
            }
        }

        private void Expect(string word)
        {
            if (string.CompareOrdinal(_s, _i, word, 0, word.Length) != 0)
            {
                throw Error($"expected '{word}'");
            }

            _i += word.Length;
        }

        private JsonValue ParseObject(int depth)
        {
            _i++; // {
            var members = new List<KeyValuePair<string, JsonValue>>();
            var seen = new HashSet<string>(StringComparer.Ordinal);
            SkipWhitespace();
            if (_i < _s.Length && _s[_i] == '}')
            {
                _i++;
                return JsonValue.FromMembers(members);
            }

            while (true)
            {
                SkipWhitespace();
                if (_i >= _s.Length || _s[_i] != '"')
                {
                    throw Error("expected a member name");
                }

                string name = ParseString();
                if (!seen.Add(name))
                {
                    throw Error($"duplicate member '{name}'");
                }

                SkipWhitespace();
                if (_i >= _s.Length || _s[_i] != ':')
                {
                    throw Error("expected ':'");
                }

                _i++;
                SkipWhitespace();
                members.Add(new KeyValuePair<string, JsonValue>(name, ParseValue(depth + 1)));
                SkipWhitespace();
                if (_i >= _s.Length)
                {
                    throw Error("unexpected end in object");
                }

                if (_s[_i] == ',')
                {
                    _i++;
                    continue;
                }

                if (_s[_i] == '}')
                {
                    _i++;
                    return JsonValue.FromMembers(members);
                }

                throw Error("expected ',' or '}'");
            }
        }

        private JsonValue ParseArray(int depth)
        {
            _i++; // [
            var items = new List<JsonValue>();
            SkipWhitespace();
            if (_i < _s.Length && _s[_i] == ']')
            {
                _i++;
                return JsonValue.FromItems(items);
            }

            while (true)
            {
                SkipWhitespace();
                items.Add(ParseValue(depth + 1));
                SkipWhitespace();
                if (_i >= _s.Length)
                {
                    throw Error("unexpected end in array");
                }

                if (_s[_i] == ',')
                {
                    _i++;
                    continue;
                }

                if (_s[_i] == ']')
                {
                    _i++;
                    return JsonValue.FromItems(items);
                }

                throw Error("expected ',' or ']'");
            }
        }

        private string ParseString()
        {
            _i++; // opening quote
            var sb = new StringBuilder();
            while (true)
            {
                if (_i >= _s.Length)
                {
                    throw Error("unterminated string");
                }

                char c = _s[_i++];
                if (c == '"')
                {
                    return sb.ToString();
                }

                if (c < 0x20)
                {
                    throw Error("control character in string");
                }

                if (c != '\\')
                {
                    sb.Append(c);
                    continue;
                }

                if (_i >= _s.Length)
                {
                    throw Error("unterminated escape");
                }

                char e = _s[_i++];
                switch (e)
                {
                    case '"': sb.Append('"'); break;
                    case '\\': sb.Append('\\'); break;
                    case '/': sb.Append('/'); break;
                    case 'b': sb.Append('\b'); break;
                    case 'f': sb.Append('\f'); break;
                    case 'n': sb.Append('\n'); break;
                    case 'r': sb.Append('\r'); break;
                    case 't': sb.Append('\t'); break;
                    case 'u':
                        if (_i + 4 > _s.Length)
                        {
                            throw Error("short \\u escape");
                        }

                        int code = 0;
                        for (int k = 0; k < 4; k++)
                        {
                            int h = HexValue(_s[_i + k]);
                            if (h < 0)
                            {
                                throw Error("bad \\u escape");
                            }

                            code = (code << 4) | h;
                        }

                        _i += 4;
                        sb.Append((char)code);
                        break;
                    default:
                        throw Error($"bad escape '\\{e}'");
                }
            }
        }

        private static int HexValue(char c)
        {
            if (c >= '0' && c <= '9') return c - '0';
            if (c >= 'a' && c <= 'f') return c - 'a' + 10;
            if (c >= 'A' && c <= 'F') return c - 'A' + 10;
            return -1;
        }

        private JsonValue ParseNumber()
        {
            int start = _i;
            bool integer = true;
            if (_s[_i] == '-')
            {
                _i++;
            }

            if (_i >= _s.Length)
            {
                throw Error("bad number");
            }

            if (_s[_i] == '0')
            {
                _i++;
            }
            else if (_s[_i] >= '1' && _s[_i] <= '9')
            {
                while (_i < _s.Length && _s[_i] >= '0' && _s[_i] <= '9') _i++;
            }
            else
            {
                throw Error("bad number");
            }

            if (_i < _s.Length && _s[_i] == '.')
            {
                integer = false;
                _i++;
                int digits = _i;
                while (_i < _s.Length && _s[_i] >= '0' && _s[_i] <= '9') _i++;
                if (_i == digits) throw Error("bad fraction");
            }

            if (_i < _s.Length && (_s[_i] == 'e' || _s[_i] == 'E'))
            {
                integer = false;
                _i++;
                if (_i < _s.Length && (_s[_i] == '+' || _s[_i] == '-')) _i++;
                int digits = _i;
                while (_i < _s.Length && _s[_i] >= '0' && _s[_i] <= '9') _i++;
                if (_i == digits) throw Error("bad exponent");
            }

            string text = _s.Substring(start, _i - start);
            double value;
            try
            {
                value = double.Parse(text, NumberStyles.Float, CultureInfo.InvariantCulture);
            }
            catch (OverflowException)
            {
                // .NET Framework throws here where .NET Core returns infinity; refuse both the same way.
                throw Error("number out of range");
            }

            if (double.IsInfinity(value) || double.IsNaN(value))
            {
                throw Error("number out of range");
            }

            return JsonValue.FromNumber(text, value, integer);
        }
    }
}
