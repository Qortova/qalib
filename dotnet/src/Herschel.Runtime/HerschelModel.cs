using System;
using System.Collections.Generic;
using System.IO;
using System.Linq;
using System.Text;
using Herschel.Runtime.Json;

namespace Herschel.Runtime
{
    /// <summary>A confidence limit stored in a model file (model-format spec §7).</summary>
    public sealed class ConfidenceLimit
    {
        internal ConfidenceLimit(double confidence, string method, double value)
        {
            Confidence = confidence;
            Method = method;
            Value = value;
        }

        /// <summary>The confidence level, for example 0.95.</summary>
        public double Confidence { get; }

        /// <summary>The formula used, for example <c>f-new-observation</c> or <c>jackson-mudholkar</c>.</summary>
        public string Method { get; }

        /// <summary>The limit.</summary>
        public double Value { get; }
    }

    /// <summary>A named set of T² and Q limits (model-format spec §7).</summary>
    public sealed class LimitSet
    {
        internal LimitSet(string name, IReadOnlyList<ConfidenceLimit> t2, IReadOnlyList<ConfidenceLimit> q, string notes)
        {
            Name = name;
            T2Limits = t2;
            QLimits = q;
            Notes = notes;
        }

        /// <summary>The set's name, for example <c>theoretical</c> or <c>cross-validated</c>.</summary>
        public string Name { get; }

        /// <summary>T² limits, in increasing confidence.</summary>
        public IReadOnlyList<ConfidenceLimit> T2Limits { get; }

        /// <summary>Q limits, at the same confidence levels.</summary>
        public IReadOnlyList<ConfidenceLimit> QLimits { get; }

        /// <summary>Free text describing how the set was made.</summary>
        public string Notes { get; }
    }

    /// <summary>
    /// A verified, parsed Herschel model file. Immutable and safe to share between threads.
    /// Load one with <see cref="Load(string)"/>, then call <see cref="Apply(double[][], double[], bool)"/>.
    /// </summary>
    public sealed class HerschelModel
    {
        private static readonly string[] TopLevel =
        {
            "sha256", "format", "format_version", "model_id", "created", "producer", "axis", "steps",
            "model", "limits", "metadata", "extensions",
        };

        private readonly List<Step> _steps = new List<Step>();
        private readonly double[] _axis;
        private readonly double[] _xMean;
        private readonly double[] _rotations; // p x A
        private readonly double[] _loadings;  // p x A
        private readonly double[] _scoreVariance;
        private readonly double[]? _coefficients; // p x m
        private readonly double[]? _intercept;
        private readonly int _p;

        private HerschelModel(JsonValue doc, string sha256)
        {
            Sha256 = sha256;
            foreach (string key in TopLevel.Where(k => k != "sha256"))
            {
                Format.Required(doc, key, "the file");
            }

            ModelId = Format.String(doc.Get("model_id"), "model_id");
            Created = Format.String(doc.Get("created"), "created");
            FormatVersion = Format.String(doc.Get("format_version"), "format_version");

            var axis = doc.Get("axis")!;
            Format.Members(axis, "axis", "unit", "values", "match_tolerance");
            AxisUnit = Format.String(axis.Get("unit"), "axis.unit");
            if (Array.IndexOf(new[] { "nm", "um", "cm-1", "index" }, AxisUnit) < 0)
            {
                throw Format.Malformed($"axis.unit '{AxisUnit}' is not one of nm, um, cm-1, index.");
            }

            _axis = Format.Array(axis.Get("values"), "axis.values", out int[] axisShape);
            if (axisShape.Length != 1 || _axis.Length == 0)
            {
                throw Format.Malformed("axis.values must be a non-empty vector.");
            }

            bool up = true, down = true;
            for (int i = 1; i < _axis.Length; i++)
            {
                up &= _axis[i] > _axis[i - 1];
                down &= _axis[i] < _axis[i - 1];
            }

            if (_axis.Length > 1 && !up && !down)
            {
                throw Format.Malformed("axis.values must be strictly monotonic.");
            }

            MatchTolerance = Format.Number(axis.Get("match_tolerance"), "axis.match_tolerance");
            if (MatchTolerance < 0)
            {
                throw Format.Malformed("axis.match_tolerance must not be negative.");
            }

            var steps = Format.List(doc.Get("steps"), "steps");
            int n = _axis.Length;
            for (int i = 0; i < steps.Count; i++)
            {
                var step = Step.Parse(steps[i], $"steps[{i}]", n);
                _steps.Add(step);
                n = step.NOut;
            }

            _p = n;
            var m = doc.Get("model")!;
            if (m.Kind != JsonKind.Object || m.Get("type") == null)
            {
                throw Format.Malformed("model must be an object with a type.");
            }

            ModelType = Format.String(m.Get("type"), "model.type");
            string[] baseMembers = { "type", "algorithm", "n_components", "n_calibration", "x_mean", "rotations", "loadings", "score_variance" };
            switch (ModelType)
            {
                case "pca":
                    Format.Members(m, "model", baseMembers);
                    break;
                case "pls":
                case "pcr":
                    Format.Members(m, "model", baseMembers.Concat(new[] { "coefficients", "intercept", "responses" }).ToArray());
                    break;
                case "plsda":
                    Format.Members(m, "model", baseMembers.Concat(new[] { "coefficients", "intercept", "classes" }).ToArray());
                    break;
                default:
                    throw new ModelFileException(ModelErrorCode.UnknownType, $"model has unknown type '{ModelType}'.");
            }

            Algorithm = Format.String(m.Get("algorithm"), "model.algorithm");
            int a = NComponents = Format.Integer(m.Get("n_components"), "model.n_components", 1);
            NCalibration = Format.Integer(m.Get("n_calibration"), "model.n_calibration", 2);
            _xMean = Format.Array(m, "x_mean", "model", _p);
            _rotations = Format.Array(m, "rotations", "model", _p, a);
            _loadings = Format.Array(m, "loadings", "model", _p, a);
            _scoreVariance = Format.Array(m, "score_variance", "model", a);
            if (_scoreVariance.Any(v => !(v > 0)))
            {
                throw Format.Malformed("model.score_variance must be positive.");
            }

            if (ModelType != "pca")
            {
                string labelsKey = ModelType == "plsda" ? "classes" : "responses";
                var labels = Format.List(m.Get(labelsKey), "model." + labelsKey);
                if (labels.Count == 0 || labels.Any(l => l.Kind != JsonKind.String))
                {
                    throw Format.Malformed($"model.{labelsKey} must be a list of strings.");
                }

                if (ModelType == "plsda" && labels.Count < 2)
                {
                    throw Format.Malformed("model.classes needs at least 2 classes.");
                }

                var names = labels.Select(l => l.Text!).ToArray();
                _coefficients = Format.Array(m, "coefficients", "model", _p, names.Length);
                _intercept = Format.Array(m, "intercept", "model", names.Length);
                if (ModelType == "plsda")
                {
                    Classes = names;
                }
                else
                {
                    Responses = names;
                }
            }

            var limits = doc.Get("limits")!;
            Format.Members(limits, "limits", "sets", "parameters");
            var sets = Format.List(limits.Get("sets"), "limits.sets");
            if (sets.Count == 0)
            {
                throw Format.Malformed("limits.sets must not be empty.");
            }

            var parsed = new List<LimitSet>();
            for (int i = 0; i < sets.Count; i++)
            {
                string sn = $"limits.sets[{i}]";
                Format.Members(sets[i], sn, "name", "t2", "q", "notes");
                string setName = Format.String(sets[i].Get("name"), sn + ".name");
                if (setName.Length == 0 || parsed.Any(p => p.Name == setName))
                {
                    throw Format.Malformed($"{sn}.name must be non-empty and unique.");
                }

                var t2 = ParseLimits(sets[i].Get("t2"), sn + ".t2");
                var q = ParseLimits(sets[i].Get("q"), sn + ".q");
                if (!t2.Select(l => l.Confidence).SequenceEqual(q.Select(l => l.Confidence)))
                {
                    throw Format.Malformed($"{sn}: t2 and q must list the same levels.");
                }

                parsed.Add(new LimitSet(setName, t2, q, Format.String(sets[i].Get("notes"), sn + ".notes")));
            }

            LimitSets = parsed;
            T2Limits = parsed[0].T2Limits;
            QLimits = parsed[0].QLimits;

            if (limits.Get("parameters")!.Kind != JsonKind.Object)
            {
                throw Format.Malformed("limits.parameters must be an object.");
            }

            var meta = doc.Get("metadata")!;
            if (meta.Kind == JsonKind.Object)
            {
                Name = meta.Get("name")?.Kind == JsonKind.String ? meta.Get("name")!.Text : null;
                Description = meta.Get("description")?.Kind == JsonKind.String ? meta.Get("description")!.Text : null;
            }
        }

        private static IReadOnlyList<ConfidenceLimit> ParseLimits(JsonValue? v, string name)
        {
            var entries = Format.List(v, name);
            if (entries.Count == 0)
            {
                throw Format.Malformed($"{name} must not be empty.");
            }

            var list = new List<ConfidenceLimit>();
            for (int j = 0; j < entries.Count; j++)
            {
                string en = $"{name}[{j}]";
                Format.Members(entries[j], en, "confidence", "method", "value");
                double c = Format.Number(entries[j].Get("confidence"), en + ".confidence");
                if (!(c > 0 && c < 1) || (list.Count > 0 && c <= list[list.Count - 1].Confidence))
                {
                    throw Format.Malformed($"{name} confidences must increase within (0, 1).");
                }

                list.Add(new ConfidenceLimit(c, Format.String(entries[j].Get("method"), en + ".method"), Format.Number(entries[j].Get("value"), en + ".value")));
            }

            return list;
        }

        /// <summary>The file's SHA-256 digest: its identity.</summary>
        public string Sha256 { get; }

        /// <summary>The writer's UUID for the model.</summary>
        public string ModelId { get; }

        /// <summary>When the file was written (UTC, ISO 8601).</summary>
        public string Created { get; }

        /// <summary>The file's format version, for example "1.0".</summary>
        public string FormatVersion { get; }

        /// <summary>"pca", "pls", "pcr" or "plsda".</summary>
        public string ModelType { get; }

        /// <summary>The fitting algorithm, for information.</summary>
        public string Algorithm { get; }

        /// <summary>The number of components A.</summary>
        public int NComponents { get; }

        /// <summary>The number of calibration samples.</summary>
        public int NCalibration { get; }

        /// <summary>The axis unit: "nm", "um", "cm-1" or "index".</summary>
        public string AxisUnit { get; }

        /// <summary>The axis the input spectra must have.</summary>
        public IReadOnlyList<double> Axis => _axis;

        /// <summary>The largest allowed difference between an input axis and <see cref="Axis"/>, in axis units.</summary>
        public double MatchTolerance { get; }

        /// <summary>The number of points per input spectrum.</summary>
        public int NPoints => _axis.Length;

        /// <summary>Response names for PLS and PCR models; null otherwise.</summary>
        public IReadOnlyList<string>? Responses { get; }

        /// <summary>Class labels for PLS-DA models; null otherwise.</summary>
        public IReadOnlyList<string>? Classes { get; }

        /// <summary>The model's limit sets (spec §7); the first is the default.</summary>
        public IReadOnlyList<LimitSet> LimitSets { get; }

        /// <summary>The default set's T² limits, in increasing confidence.</summary>
        public IReadOnlyList<ConfidenceLimit> T2Limits { get; }

        /// <summary>The default set's Q limits, at the same confidence levels.</summary>
        public IReadOnlyList<ConfidenceLimit> QLimits { get; }

        /// <summary>metadata.name, if present.</summary>
        public string? Name { get; }

        /// <summary>metadata.description, if present.</summary>
        public string? Description { get; }

        /// <summary>The highest model-file major version this runtime reads.</summary>
        public const int SupportedFormatMajor = 1;

        /// <summary>Loads and verifies a model file.</summary>
        public static HerschelModel Load(string path) => Load(File.ReadAllBytes(path));

        /// <summary>Loads and verifies a model file from a stream.</summary>
        public static HerschelModel Load(Stream stream)
        {
            using (var ms = new MemoryStream())
            {
                stream.CopyTo(ms);
                return Load(ms.ToArray());
            }
        }

        /// <summary>Loads and verifies a model file's bytes.</summary>
        public static HerschelModel Load(byte[] data)
        {
            if (data == null) throw new ArgumentNullException(nameof(data));
            string sha = Format.Verify(data);
            string text;
            try
            {
                text = new UTF8Encoding(false, true).GetString(data);
            }
            catch (ArgumentException)
            {
                throw Format.Malformed("The file is not valid UTF-8.");
            }

            JsonValue doc;
            try
            {
                doc = JsonParser.Parse(text);
            }
            catch (FormatException e)
            {
                throw Format.Malformed(e.Message);
            }

            if (doc.Kind != JsonKind.Object)
            {
                throw Format.Malformed("The file is not a JSON object.");
            }

            if (doc.Get("format")?.Kind != JsonKind.String || doc.Get("format")!.Text != Format.FormatName)
            {
                throw Format.Malformed($"format must be '{Format.FormatName}'.");
            }

            string version = doc.Get("format_version")?.Kind == JsonKind.String ? doc.Get("format_version")!.Text! : string.Empty;
            var parts = version.Split('.');
            if (parts.Length != 2 || !parts.All(p => p.Length > 0 && p.All(ch => ch >= '0' && ch <= '9')))
            {
                throw Format.Malformed("format_version must be 'MAJOR.MINOR'.");
            }

            if (parts[0].TrimStart('0') != SupportedFormatMajor.ToString(System.Globalization.CultureInfo.InvariantCulture))
            {
                throw new ModelFileException(ModelErrorCode.UnsupportedVersion,
                    $"Format {version} is not supported; this runtime reads major version {SupportedFormatMajor}.");
            }

            return new HerschelModel(doc, sha);
        }

        /// <summary>Applies the model to spectra given as rows of a rectangular array.</summary>
        public ApplyResult Apply(double[,] spectra, double[]? axis, bool checkAxis = true)
        {
            if (spectra == null) throw new ArgumentNullException(nameof(spectra));
            int n = spectra.GetLength(0), p = spectra.GetLength(1);
            var rows = new double[n][];
            for (int i = 0; i < n; i++)
            {
                rows[i] = new double[p];
                for (int j = 0; j < p; j++) rows[i][j] = spectra[i, j];
            }

            return Apply(rows, axis, checkAxis);
        }

        /// <summary>
        /// Applies the model (spec §10): predictions or classes, scores, T², Q and leverage per spectrum.
        /// The axis is required unless <paramref name="checkAxis"/> is false.
        /// </summary>
        public ApplyResult Apply(double[][] spectra, double[]? axis, bool checkAxis = true)
        {
            if (spectra == null) throw new ArgumentNullException(nameof(spectra));
            foreach (var row in spectra)
            {
                if (row == null) throw new ArgumentException("A spectrum is null.", nameof(spectra));
                foreach (double x in row)
                {
                    if (double.IsNaN(x) || double.IsInfinity(x))
                    {
                        throw new ModelFileException(ModelErrorCode.NonFiniteInput, "The spectra contain NaN or infinite values.");
                    }
                }
            }

            foreach (var row in spectra)
            {
                if (row.Length != NPoints)
                {
                    throw new ModelFileException(ModelErrorCode.ShapeMismatch, $"Spectra have {row.Length} points; the model expects {NPoints}.");
                }
            }

            if (axis == null)
            {
                if (checkAxis)
                {
                    throw new ModelFileException(ModelErrorCode.AxisMismatch, "No axis given; pass the spectra's axis or turn the axis check off explicitly.");
                }
            }
            else
            {
                bool match = axis.Length == NPoints;
                for (int i = 0; match && i < NPoints; i++)
                {
                    match = !double.IsNaN(axis[i]) && !double.IsInfinity(axis[i]) && Math.Abs(axis[i] - _axis[i]) <= MatchTolerance;
                }

                if (!match)
                {
                    throw new ModelFileException(ModelErrorCode.AxisMismatch, "The spectra's axis does not match the model's.");
                }
            }

            int count = spectra.Length, a = NComponents;
            int m = _intercept?.Length ?? 0;
            var scores = new double[count][];
            var t2 = new double[count];
            var q = new double[count];
            var leverage = new double[count];
            var predictions = m > 0 ? new double[count][] : null;
            var classes = ModelType == "plsda" ? new string[count] : null;
            for (int s = 0; s < count; s++)
            {
                double[] x = spectra[s];
                foreach (var step in _steps) x = step.Apply(x);
                var xc = new double[_p];
                for (int j = 0; j < _p; j++) xc[j] = x[j] - _xMean[j];
                var t = new double[a];
                for (int j = 0; j < _p; j++)
                {
                    for (int k = 0; k < a; k++) t[k] += xc[j] * _rotations[j * a + k];
                }

                double t2s = 0;
                for (int k = 0; k < a; k++) t2s += t[k] * t[k] / _scoreVariance[k];
                double qs = 0;
                for (int j = 0; j < _p; j++)
                {
                    double fit = 0;
                    for (int k = 0; k < a; k++) fit += t[k] * _loadings[j * a + k];
                    double e = xc[j] - fit;
                    qs += e * e;
                }

                scores[s] = t;
                t2[s] = t2s;
                q[s] = qs;
                leverage[s] = 1.0 / NCalibration + t2s / (NCalibration - 1);
                if (predictions != null)
                {
                    var y = new double[m];
                    for (int r = 0; r < m; r++) y[r] = _intercept![r];
                    for (int j = 0; j < _p; j++)
                    {
                        for (int r = 0; r < m; r++) y[r] += x[j] * _coefficients![j * m + r];
                    }

                    predictions[s] = y;
                    if (classes != null)
                    {
                        int best = 0;
                        for (int r = 1; r < m; r++)
                        {
                            if (y[r] > y[best]) best = r;
                        }

                        classes[s] = Classes![best];
                    }
                }
            }

            return new ApplyResult(predictions, classes, scores, t2, q, leverage, LimitSets);
        }
    }
}
