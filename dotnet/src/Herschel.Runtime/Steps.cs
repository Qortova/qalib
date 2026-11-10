using System;
using System.Collections.Generic;
using Herschel.Runtime.Json;

namespace Herschel.Runtime
{
    /// <summary>One preprocessing step (model-format spec §5), applied to one spectrum at a time.</summary>
    internal abstract class Step
    {
        public int NIn { get; protected set; }

        public int NOut { get; protected set; }

        public abstract double[] Apply(double[] x);

        private static readonly string[] Common = { "type", "n_in", "n_out" };

        private static string[] With(params string[] extra)
        {
            var all = new string[Common.Length + extra.Length];
            Common.CopyTo(all, 0);
            extra.CopyTo(all, Common.Length);
            return all;
        }

        public static Step Parse(JsonValue s, string name, int nIn)
        {
            if (s.Kind != JsonKind.Object || s.Get("type") == null)
            {
                throw Format.Malformed($"{name} must be an object with a type.");
            }

            string type = Format.String(s.Get("type"), name + ".type");
            Step step;
            switch (type)
            {
                case "center":
                    Format.Members(s, name, With("mean"));
                    step = new Center(Format.Array(s, "mean", name, nIn));
                    break;
                case "autoscale":
                    Format.Members(s, name, With("mean", "scale"));
                    step = new Autoscale(Format.Array(s, "mean", name, nIn), Format.Array(s, "scale", name, nIn), name);
                    break;
                case "snv":
                    Format.Members(s, name, With("ddof"));
                    step = new Snv(Format.Integer(s.Get("ddof"), name + ".ddof"), nIn, name);
                    break;
                case "msc":
                    Format.Members(s, name, With("reference"));
                    step = new Msc(Format.Array(s, "reference", name, nIn), name);
                    break;
                case "savgol":
                    Format.Members(s, name, With("window", "polyorder", "deriv", "delta", "edges", "kernel", "edge_left", "edge_right"));
                    step = SavitzkyGolay.FromJson(s, name, nIn);
                    break;
                case "detrend":
                    Format.Members(s, name, With("order", "basis"));
                    int order = Format.Integer(s.Get("order"), name + ".order");
                    step = new Detrend(Format.Array(s, "basis", name, nIn, order + 1), nIn, order + 1);
                    break;
                case "region":
                    Format.Members(s, name, With("ranges"));
                    step = Region.FromJson(s, name, nIn);
                    break;
                default:
                    throw new ModelFileException(ModelErrorCode.UnknownType, $"{name} has unknown type '{type}'.");
            }

            int declaredIn = Format.Integer(s.Get("n_in"), name + ".n_in", 1);
            int declaredOut = Format.Integer(s.Get("n_out"), name + ".n_out", 1);
            if (declaredIn != nIn)
            {
                throw Format.Malformed($"{name}.n_in is {declaredIn}; expected {nIn}.");
            }

            step.NIn = nIn;
            if (step.NOut == 0)
            {
                step.NOut = nIn;
            }

            if (declaredOut != step.NOut)
            {
                throw Format.Malformed($"{name}.n_out is {declaredOut}; expected {step.NOut}.");
            }

            return step;
        }

        /// <summary>Mean and standard deviation (two-pass) of a spectrum.</summary>
        protected static void MeanSd(double[] x, int ddof, out double mean, out double sd)
        {
            double sum = 0;
            for (int i = 0; i < x.Length; i++) sum += x[i];
            mean = sum / x.Length;
            double ss = 0;
            for (int i = 0; i < x.Length; i++)
            {
                double d = x[i] - mean;
                ss += d * d;
            }

            sd = Math.Sqrt(ss / (x.Length - ddof));
        }

        protected static bool IsConstant(double sd, double mean) =>
            sd <= Format.ConstantTolerance * Math.Max(Math.Abs(mean), 1.0);

        private sealed class Center : Step
        {
            private readonly double[] _mean;

            public Center(double[] mean) => _mean = mean;

            public override double[] Apply(double[] x)
            {
                var y = new double[x.Length];
                for (int i = 0; i < x.Length; i++) y[i] = x[i] - _mean[i];
                return y;
            }
        }

        private sealed class Autoscale : Step
        {
            private readonly double[] _mean;
            private readonly double[] _scale;

            public Autoscale(double[] mean, double[] scale, string name)
            {
                foreach (double s in scale)
                {
                    if (s == 0) throw Format.Malformed($"{name}.scale contains zeros.");
                }

                _mean = mean;
                _scale = scale;
            }

            public override double[] Apply(double[] x)
            {
                var y = new double[x.Length];
                for (int i = 0; i < x.Length; i++) y[i] = (x[i] - _mean[i]) / _scale[i];
                return y;
            }
        }

        private sealed class Snv : Step
        {
            private readonly int _ddof;

            public Snv(int ddof, int nIn, string name)
            {
                if ((ddof != 0 && ddof != 1) || nIn - ddof < 1)
                {
                    throw Format.Malformed($"{name}.ddof must be 0 or 1 and below n_in.");
                }

                _ddof = ddof;
            }

            public override double[] Apply(double[] x)
            {
                MeanSd(x, _ddof, out double mean, out double sd);
                if (IsConstant(sd, mean)) sd = 1.0;
                var y = new double[x.Length];
                for (int i = 0; i < x.Length; i++) y[i] = (x[i] - mean) / sd;
                return y;
            }
        }

        private sealed class Msc : Step
        {
            private readonly double[] _rc;
            private readonly double _refMean;
            private readonly double _rcSquares;

            public Msc(double[] reference, string name)
            {
                double sum = 0;
                foreach (double r in reference) sum += r;
                _refMean = sum / reference.Length;
                _rc = new double[reference.Length];
                double ss = 0;
                for (int i = 0; i < reference.Length; i++)
                {
                    _rc[i] = reference[i] - _refMean;
                    ss += _rc[i] * _rc[i];
                }

                if (!(ss > 0)) throw Format.Malformed($"{name}.reference is constant.");
                _rcSquares = ss;
            }

            public override double[] Apply(double[] x)
            {
                MeanSd(x, 0, out double mean, out double sd);
                double a, b;
                if (IsConstant(sd, mean))
                {
                    a = mean;
                    b = 1.0;
                }
                else
                {
                    double dot = 0;
                    for (int i = 0; i < x.Length; i++) dot += (x[i] - mean) * _rc[i];
                    b = dot / _rcSquares;
                    if (b == 0.0)
                    {
                        throw new ModelFileException(ModelErrorCode.DegenerateSpectrum, "MSC slope is zero for a spectrum.");
                    }

                    a = mean - b * _refMean;
                }

                var y = new double[x.Length];
                for (int i = 0; i < x.Length; i++) y[i] = (x[i] - a) / b;
                return y;
            }
        }

        private sealed class SavitzkyGolay : Step
        {
            private readonly double[] _kernel;
            private readonly double[] _left;  // h x w, row-major
            private readonly double[] _right; // h x w, row-major
            private readonly int _h;

            private SavitzkyGolay(double[] kernel, double[] left, double[] right, int h, int nOut)
            {
                _kernel = kernel;
                _left = left;
                _right = right;
                _h = h;
                NOut = nOut;
            }

            public static SavitzkyGolay FromJson(JsonValue s, string name, int nIn)
            {
                int w = Format.Integer(s.Get("window"), name + ".window", 3);
                if (w % 2 == 0) throw Format.Malformed($"{name}.window must be odd.");
                Format.Integer(s.Get("polyorder"), name + ".polyorder");
                Format.Integer(s.Get("deriv"), name + ".deriv");
                Format.Number(s.Get("delta"), name + ".delta");
                Format.String(s.Get("edges"), name + ".edges");
                double[] kernel = Format.Array(s, "kernel", name, w);
                double[] left = Format.Array(s.Get("edge_left"), name + ".edge_left", out int[] leftShape);
                int c = (w - 1) / 2;
                if (leftShape.Length != 2 || (leftShape[0] != 0 && leftShape[0] != c) || leftShape[1] != w)
                {
                    throw Format.Malformed($"{name}.edge_left must have shape [0 or {c}, {w}].");
                }

                int h = leftShape[0];
                double[] right = Format.Array(s, "edge_right", name, h, w);
                if (nIn < w) throw Format.Malformed($"{name}.window is larger than n_in.");
                return new SavitzkyGolay(kernel, left, right, h, h > 0 ? nIn : nIn - 2 * c);
            }

            public override double[] Apply(double[] x)
            {
                int n = x.Length;
                int w = _kernel.Length;
                int c = (w - 1) / 2;
                var interior = new double[n - 2 * c];
                for (int i = c; i < n - c; i++)
                {
                    double sum = 0;
                    for (int m = 0; m < w; m++) sum += _kernel[m] * x[i - c + m];
                    interior[i - c] = sum;
                }

                if (_h == 0) return interior;
                var y = new double[n];
                Array.Copy(interior, 0, y, c, interior.Length);
                for (int i = 0; i < _h; i++)
                {
                    double l = 0, r = 0;
                    for (int m = 0; m < w; m++)
                    {
                        l += _left[i * w + m] * x[m];
                        r += _right[i * w + m] * x[n - w + m];
                    }

                    y[i] = l;
                    y[n - _h + i] = r;
                }

                return y;
            }
        }

        private sealed class Detrend : Step
        {
            private readonly double[] _basis; // n x k, row-major
            private readonly int _n;
            private readonly int _k;

            public Detrend(double[] basis, int n, int k)
            {
                _basis = basis;
                _n = n;
                _k = k;
            }

            public override double[] Apply(double[] x)
            {
                var c = new double[_k];
                for (int i = 0; i < _n; i++)
                {
                    for (int j = 0; j < _k; j++) c[j] += _basis[i * _k + j] * x[i];
                }

                var y = new double[_n];
                for (int i = 0; i < _n; i++)
                {
                    double fit = 0;
                    for (int j = 0; j < _k; j++) fit += _basis[i * _k + j] * c[j];
                    y[i] = x[i] - fit;
                }

                return y;
            }
        }

        private sealed class Region : Step
        {
            private readonly int[] _indices;

            private Region(int[] indices)
            {
                _indices = indices;
                NOut = indices.Length;
            }

            public static Region FromJson(JsonValue s, string name, int nIn)
            {
                var ranges = Format.List(s.Get("ranges"), name + ".ranges");
                if (ranges.Count == 0) throw Format.Malformed($"{name}.ranges must not be empty.");
                var idx = new List<int>();
                int last = 0;
                foreach (var r in ranges)
                {
                    var pair = Format.List(r, name + ".ranges");
                    if (pair.Count != 2) throw Format.Malformed($"{name}.ranges entries must be [start, stop].");
                    int a = Format.Integer(pair[0], name + ".ranges");
                    int b = Format.Integer(pair[1], name + ".ranges");
                    if (!(last <= a && a < b && b <= nIn))
                    {
                        throw Format.Malformed($"{name}.ranges must be sorted, disjoint and within 0..{nIn}.");
                    }

                    for (int i = a; i < b; i++) idx.Add(i);
                    last = b;
                }

                return new Region(idx.ToArray());
            }

            public override double[] Apply(double[] x)
            {
                var y = new double[_indices.Length];
                for (int i = 0; i < _indices.Length; i++) y[i] = x[_indices[i]];
                return y;
            }
        }
    }
}
