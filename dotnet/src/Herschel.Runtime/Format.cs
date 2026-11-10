using System;
using System.Collections.Generic;
using System.Linq;
using System.Security.Cryptography;
using System.Text;
using Herschel.Runtime.Json;

namespace Herschel.Runtime
{
    /// <summary>Encoding rules of the model file (model-format spec §1-2) and member-reading helpers.</summary>
    internal static class Format
    {
        public const string FormatName = "herschel-model";
        public const int DigestStart = 11;
        public const int DigestEnd = 75; // exclusive
        public const double ConstantTolerance = 1e-10; // spec §5, decision D-014

        private static readonly byte[] Prefix = Encoding.ASCII.GetBytes("{\"sha256\":\"");

        /// <summary>Checks the fixed prefix and the digest; returns the digest.</summary>
        public static string Verify(byte[] data)
        {
            bool ok = data.Length > DigestEnd;
            for (int i = 0; ok && i < Prefix.Length; i++)
            {
                ok = data[i] == Prefix[i];
            }

            for (int i = DigestStart; ok && i < DigestEnd; i++)
            {
                byte b = data[i];
                ok = (b >= (byte)'0' && b <= (byte)'9') || (b >= (byte)'a' && b <= (byte)'f');
            }

            if (!ok || data[DigestEnd] != (byte)'"')
            {
                throw new ModelFileException(ModelErrorCode.Malformed,
                    "The file does not start with {\"sha256\":\"<64 hex>\".");
            }

            string stored = Encoding.ASCII.GetString(data, DigestStart, 64);
            var zeroed = (byte[])data.Clone();
            for (int i = DigestStart; i < DigestEnd; i++)
            {
                zeroed[i] = (byte)'0';
            }

            byte[] hash;
            using (var sha = SHA256.Create())
            {
                hash = sha.ComputeHash(zeroed);
            }

            var sb = new StringBuilder(64);
            foreach (byte b in hash)
            {
                sb.Append(b.ToString("x2", System.Globalization.CultureInfo.InvariantCulture));
            }

            if (sb.ToString() != stored)
            {
                throw new ModelFileException(ModelErrorCode.HashMismatch,
                    "The content does not match its SHA-256 digest.");
            }

            return stored;
        }

        public static ModelFileException Malformed(string message) =>
            new ModelFileException(ModelErrorCode.Malformed, message);

        /// <summary>Checks an object's members: unknown ones are UNKNOWN_MEMBER, missing ones MALFORMED.</summary>
        public static void Members(JsonValue? obj, string name, params string[] required)
        {
            if (obj == null || obj.Kind != JsonKind.Object)
            {
                throw Malformed($"{name} must be an object.");
            }

            var unknown = obj.Members!.Select(m => m.Key).Where(k => System.Array.IndexOf(required, k) < 0).ToList();
            if (unknown.Count > 0)
            {
                throw new ModelFileException(ModelErrorCode.UnknownMember,
                    $"{name} has unknown member(s) {string.Join(", ", unknown)}.");
            }

            var missing = required.Where(k => obj.Get(k) == null).ToList();
            if (missing.Count > 0)
            {
                throw Malformed($"{name} is missing {string.Join(", ", missing)}.");
            }
        }

        public static JsonValue Required(JsonValue obj, string key, string name) =>
            obj.Get(key) ?? throw Malformed($"{name}.{key} is missing.");

        public static string String(JsonValue? v, string name)
        {
            if (v == null || v.Kind != JsonKind.String)
            {
                throw Malformed($"{name} must be a string.");
            }

            return v.Text!;
        }

        public static double Number(JsonValue? v, string name)
        {
            if (v == null || v.Kind != JsonKind.Number)
            {
                throw Malformed($"{name} must be a number.");
            }

            return v.Number;
        }

        public static int Integer(JsonValue? v, string name, int minimum = 0)
        {
            if (v == null || v.Kind != JsonKind.Number || !v.IsInteger || v.Number < minimum || v.Number > int.MaxValue)
            {
                throw Malformed($"{name} must be an integer >= {minimum}.");
            }

            return (int)v.Number;
        }

        public static List<JsonValue> List(JsonValue? v, string name)
        {
            if (v == null || v.Kind != JsonKind.Array)
            {
                throw Malformed($"{name} must be an array.");
            }

            return v.Items!;
        }

        /// <summary>Decodes an array object (§1.2). Non-finite values are refused unless allowed (test inputs).</summary>
        public static double[] Array(JsonValue? v, string name, out int[] shape, bool allowNonFinite = false)
        {
            if (v == null || v.Kind != JsonKind.Object || v.Members!.Count != 3 ||
                v.Get("dtype") == null || v.Get("shape") == null || v.Get("data") == null)
            {
                throw Malformed($"{name} is not an array object.");
            }

            if (String(v.Get("dtype"), name + ".dtype") != "f8")
            {
                throw Malformed($"{name} must have dtype 'f8'.");
            }

            var dims = List(v.Get("shape"), name + ".shape");
            shape = new int[dims.Count];
            long count = 1;
            for (int i = 0; i < dims.Count; i++)
            {
                shape[i] = Integer(dims[i], name + ".shape");
                count *= shape[i];
            }

            string data = String(v.Get("data"), name + ".data");
            byte[] raw = DecodeBase64(data, name);
            if (raw.LongLength != 8 * count)
            {
                throw Malformed($"{name} holds {raw.Length} bytes for {count} values.");
            }

            var values = new double[count];
            bool swap = !BitConverter.IsLittleEndian;
            for (long i = 0; i < count; i++)
            {
                if (swap)
                {
                    System.Array.Reverse(raw, (int)(8 * i), 8);
                }

                double x = BitConverter.ToDouble(raw, (int)(8 * i));
                if (!allowNonFinite && (double.IsNaN(x) || double.IsInfinity(x)))
                {
                    throw Malformed($"{name} contains NaN or infinite values.");
                }

                values[i] = x;
            }

            return values;
        }

        /// <summary>An array that must have exactly this shape.</summary>
        public static double[] Array(JsonValue obj, string key, string name, params int[] expected)
        {
            var a = Array(Required(obj, key, name), $"{name}.{key}", out int[] shape);
            if (!shape.SequenceEqual(expected))
            {
                throw Malformed($"{name}.{key} has shape [{string.Join(", ", shape)}]; expected [{string.Join(", ", expected)}].");
            }

            return a;
        }

        private static byte[] DecodeBase64(string s, string name)
        {
            // Strict RFC 4648 §4: the standard alphabet, padded, no whitespace.
            if (s.Length % 4 != 0)
            {
                throw Malformed($"{name}.data is not valid base64.");
            }

            for (int i = 0; i < s.Length; i++)
            {
                char c = s[i];
                bool ok = (c >= 'A' && c <= 'Z') || (c >= 'a' && c <= 'z') || (c >= '0' && c <= '9') || c == '+' || c == '/' ||
                          (c == '=' && i >= s.Length - 2 && (i == s.Length - 1 || s[s.Length - 1] == '='));
                if (!ok)
                {
                    throw Malformed($"{name}.data is not valid base64.");
                }
            }

            try
            {
                return Convert.FromBase64String(s);
            }
            catch (FormatException)
            {
                throw Malformed($"{name}.data is not valid base64.");
            }
        }
    }
}
