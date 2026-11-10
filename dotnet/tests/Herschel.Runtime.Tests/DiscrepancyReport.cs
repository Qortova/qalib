using System;
using System.IO;
using System.Linq;
using Herschel.Runtime.Json;
using Xunit;
using Xunit.Abstractions;

namespace Herschel.Runtime.Tests
{
    /// <summary>
    /// Reports the largest difference from the reference outputs, per case, in units of the quantity's
    /// largest magnitude. It always passes; it gives the measured numbers behind decision T-1.
    /// Run: dotnet test --logger "console;verbosity=detailed" --filter DiscrepancyReport
    /// </summary>
    public class DiscrepancyReport
    {
        private readonly ITestOutputHelper _out;

        public DiscrepancyReport(ITestOutputHelper output) => _out = output;

        [Fact]
        public void LargestRelativeDifferences()
        {
            var dir = new DirectoryInfo(AppContext.BaseDirectory);
            while (!File.Exists(Path.Combine(dir!.FullName, "golden", "index.json"))) dir = dir.Parent;
            string root = Path.Combine(dir.FullName, "golden");
            var index = JsonParser.Parse(File.ReadAllText(Path.Combine(root, "index.json")));
            double overall = 0;
            foreach (var c in index.Get("cases")!.Items!)
            {
                var model = HerschelModel.Load(Path.Combine(root, c.Get("model")!.Text!));
                var input = JsonParser.Parse(File.ReadAllText(Path.Combine(root, c.Get("input")!.Text!)));
                var exp = JsonParser.Parse(File.ReadAllText(Path.Combine(root, c.Get("expected")!.Text!)));
                var spectraFlat = Format.Array(input.Get("spectra"), "spectra", out int[] shape);
                var spectra = Enumerable.Range(0, shape[0]).Select(i => spectraFlat.Skip(i * shape[1]).Take(shape[1]).ToArray()).ToArray();
                var r = model.Apply(spectra, Format.Array(input.Get("axis"), "axis", out _));
                double Worst(double[] actual, string key)
                {
                    var e = Format.Array(exp.Get(key), key, out _);
                    double scale = Math.Max(e.Max(Math.Abs), 1e-300);
                    return actual.Select((a, i) => Math.Abs(a - e[i]) / scale).Max();
                }

                var worst = new[]
                {
                    ("t2", Worst(r.T2.ToArray(), "t2")),
                    ("q", Worst(r.Q.ToArray(), "q")),
                    ("scores", Worst(r.Scores.SelectMany(s => s).ToArray(), "scores")),
                    ("predictions", r.Predictions == null ? 0 : Worst(r.Predictions.SelectMany(p => p).ToArray(), "predictions")),
                };
                overall = Math.Max(overall, worst.Max(w => w.Item2));
                _out.WriteLine($"{c.Get("name")!.Text,-28} " + string.Join("  ", worst.Select(w => $"{w.Item1} {w.Item2:E1}")));
            }

            _out.WriteLine($"largest: {overall:E1} (T-1 allows 1e-12 of the scale plus 1e-9 relative)");
        }
    }
}
