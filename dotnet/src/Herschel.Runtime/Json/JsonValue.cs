using System.Collections.Generic;

namespace Herschel.Runtime.Json
{
    /// <summary>The kinds of JSON value.</summary>
    internal enum JsonKind
    {
        Object,
        Array,
        String,
        Number,
        True,
        False,
        Null,
    }

    /// <summary>A parsed JSON value. Objects keep member order; duplicate members are refused at parse time.</summary>
    internal sealed class JsonValue
    {
        private JsonValue(JsonKind kind) => Kind = kind;

        public JsonKind Kind { get; }

        /// <summary>The string value, or the number's source text.</summary>
        public string? Text { get; private set; }

        public double Number { get; private set; }

        /// <summary>True when the number was written without a fraction or exponent.</summary>
        public bool IsInteger { get; private set; }

        public List<JsonValue>? Items { get; private set; }

        public List<KeyValuePair<string, JsonValue>>? Members { get; private set; }

        public static readonly JsonValue True = new JsonValue(JsonKind.True);
        public static readonly JsonValue False = new JsonValue(JsonKind.False);
        public static readonly JsonValue Null = new JsonValue(JsonKind.Null);

        public static JsonValue FromString(string s) => new JsonValue(JsonKind.String) { Text = s };

        public static JsonValue FromNumber(string text, double value, bool isInteger) =>
            new JsonValue(JsonKind.Number) { Text = text, Number = value, IsInteger = isInteger };

        public static JsonValue FromItems(List<JsonValue> items) => new JsonValue(JsonKind.Array) { Items = items };

        public static JsonValue FromMembers(List<KeyValuePair<string, JsonValue>> members) =>
            new JsonValue(JsonKind.Object) { Members = members };

        /// <summary>The member with this name, or null.</summary>
        public JsonValue? Get(string name)
        {
            if (Members == null)
            {
                return null;
            }

            foreach (var m in Members)
            {
                if (m.Key == name)
                {
                    return m.Value;
                }
            }

            return null;
        }
    }
}
