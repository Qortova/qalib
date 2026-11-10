using System;
using System.Collections.Generic;
using System.IO;
using System.Linq;
using Herschel.Runtime.Json;
using Xunit;

namespace Herschel.Runtime.Tests
{
    /// <summary>
    /// The C# runtime against the golden files (golden/index.json): every case within the tolerance of
    /// decision T-1, and every invalid file or input refused with its code.
    /// </summary>
    public class GoldenTests
    {
        private static readonly string Root = FindGolden();
        private static readonly JsonValue Index = JsonParser.Parse(File.ReadAllText(Path.Combine(Root, "index.json")));

        private static string FindGolden()
        {
            var dir = new DirectoryInfo(AppContext.BaseDirectory);
            while (dir != null)
            {
                string candidate = Path.Combine(dir.FullName, "golden");
                if (File.Exists(Path.Combine(candidate, "index.json")))
                {
                    return candidate;
                }

                dir = dir.Parent;
            }

            throw new InvalidOperationException("golden/index.json not found above " + AppContext.BaseDirectory);
        }

        private static IEnumerable<JsonValue> Items(string key) => Index.Get(key)!.Items!;

        public static IEnumerable<object[]> Cases() => Items("cases").Select(c => new object[] { c.Get("name")!.Text! });

        public static IEnumerable<object[]> InvalidFiles() => Items("invalid_files").Select(c => new object[] { c.Get("file")!.Text! });

        public static IEnumerable<object[]> ValidFiles() => Items("valid_files").Select(c => new object[] { c.Get("file")!.Text! });

        public static IEnumerable<object[]> InvalidInputs() => Items("invalid_inputs").Select(c => new object[] { c.Get("input")!.Text! });

        private static JsonValue Read(string relative) => JsonParser.Parse(File.ReadAllText(Path.Combine(Root, relative)));

        private static double[] Vector(JsonValue? v, string name) => Format.Array(v, name, out _, allowNonFinite: true);

        private static double[][] Matrix(JsonValue? v, string name)
        {
            var flat = Format.Array(v, name, out int[] shape, allowNonFinite: true);
            int cols = shape.Length == 2 ? shape[1] : 1;
            return Enumerable.Range(0, shape[0]).Select(i => flat.Skip(i * cols).Take(cols).ToArray()).ToArray();
        }

        private static void Agree(IReadOnlyList<double> actual, double[] expected, string what)
        {
            var tol = Index.Get("tolerance")!;
            double rtol = tol.Get("rtol")!.Number, atolRel = tol.Get("atol_relative")!.Number;
            double scale = Math.Max(expected.Max(Math.Abs), 1e-300);
            Assert.Equal(expected.Length, actual.Count);
            for (int i = 0; i < expected.Length; i++)
            {
                double allowed = atolRel * scale + rtol * Math.Abs(expected[i]);
                Assert.True(Math.Abs(actual[i] - expected[i]) <= allowed,
                    $"{what}[{i}]: {actual[i]:R} vs {expected[i]:R} (allowed {allowed:E2})");
            }
        }

        [Theory]
        [MemberData(nameof(Cases))]
        public void ReproducesCase(string name)
        {
            var c = Items("cases").Single(x => x.Get("name")!.Text == name);
            var model = HerschelModel.Load(Path.Combine(Root, c.Get("model")!.Text!));
            var input = Read(c.Get("input")!.Text!);
            var expected = Read(c.Get("expected")!.Text!);
            var r = model.Apply(Matrix(input.Get("spectra"), "spectra"), Vector(input.Get("axis"), "axis"));

            Agree(r.Scores.SelectMany(s => s).ToArray(), Vector(expected.Get("scores"), "scores"), "scores");
            Agree(r.T2, Vector(expected.Get("t2"), "t2"), "t2");
            Agree(r.Q, Vector(expected.Get("q"), "q"), "q");
            Agree(r.Leverage, Vector(expected.Get("leverage"), "leverage"), "leverage");
            if (expected.Get("predictions")!.Kind == JsonKind.Null)
            {
                Assert.Null(r.Predictions);
            }
            else
            {
                Agree(r.Predictions!.SelectMany(p => p).ToArray(), Vector(expected.Get("predictions"), "predictions"), "predictions");
            }

            if (expected.Get("classes")!.Kind == JsonKind.Null)
            {
                Assert.Null(r.Classes);
            }
            else
            {
                Assert.Equal(expected.Get("classes")!.Items!.Select(x => x.Text!), r.Classes!);
            }

            var t2Limits = expected.Get("t2_limit")!.Items!;
            Assert.Equal(t2Limits.Select(l => l.Get("value")!.Number), r.T2Limits.Select(l => l.Value));
            var qLimits = expected.Get("q_limit")!.Items!;
            Assert.Equal(qLimits.Select(l => l.Get("value")!.Number), r.QLimits.Select(l => l.Value));

            var sets = expected.Get("limit_sets")!.Items!;
            Assert.Equal(sets.Select(s => s.Get("name")!.Text!), r.LimitSets.Select(s => s.Name));
            for (int i = 0; i < sets.Count; i++)
            {
                Assert.Equal(sets[i].Get("t2")!.Items!.Select(l => l.Get("value")!.Number), r.LimitSets[i].T2Limits.Select(l => l.Value));
                Assert.Equal(sets[i].Get("q")!.Items!.Select(l => l.Get("value")!.Number), r.LimitSets[i].QLimits.Select(l => l.Value));
                Assert.Equal(sets[i].Get("t2")!.Items!.Select(l => l.Get("confidence")!.Number), r.LimitSets[i].T2Limits.Select(l => l.Confidence));
            }

            if (r.LimitSets.Count > 1)
            {
                var byName = r.IsOutlier(limits: r.LimitSets[1].Name);
                Assert.Equal(r.Q.Count, byName.Length);
                Assert.Throws<ArgumentException>(() => r.IsOutlier(limits: "no-such-set"));
            }
        }

        [Theory]
        [MemberData(nameof(InvalidFiles))]
        public void RefusesInvalidFile(string file)
        {
            var item = Items("invalid_files").Single(x => x.Get("file")!.Text == file);
            var e = Assert.Throws<ModelFileException>(() => HerschelModel.Load(Path.Combine(Root, file)));
            Assert.Equal(item.Get("code")!.Text, e.CodeText);
        }

        [Theory]
        [MemberData(nameof(ValidFiles))]
        public void LoadsValidFile(string file)
        {
            var model = HerschelModel.Load(Path.Combine(Root, file));
            Assert.Equal(64, model.Sha256.Length);
        }

        [Theory]
        [MemberData(nameof(InvalidInputs))]
        public void RefusesInvalidInput(string inputFile)
        {
            var item = Items("invalid_inputs").Single(x => x.Get("input")!.Text == inputFile);
            var model = HerschelModel.Load(Path.Combine(Root, item.Get("model")!.Text!));
            var input = Read(inputFile);
            var axisValue = input.Get("axis");
            double[]? axis = axisValue == null ? null : Vector(axisValue, "axis");
            bool checkAxis = item.Get("check_axis")!.Kind == JsonKind.True;
            var e = Assert.Throws<ModelFileException>(() => model.Apply(Matrix(input.Get("spectra"), "spectra"), axis, checkAxis));
            Assert.Equal(item.Get("code")!.Text, e.CodeText);
        }
    }
}
