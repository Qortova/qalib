using System;
using System.Collections.Generic;
using System.Linq;

namespace Herschel.Runtime
{
    /// <summary>What a model gives for each spectrum (model-format spec §10).</summary>
    public sealed class ApplyResult
    {
        internal ApplyResult(double[][]? predictions, string[]? classes, double[][] scores, double[] t2, double[] q,
            double[] leverage, IReadOnlyList<LimitSet> limitSets)
        {
            Predictions = predictions;
            Classes = classes;
            Scores = scores;
            T2 = t2;
            Q = q;
            Leverage = leverage;
            LimitSets = limitSets;
        }

        /// <summary>
        /// Predictions per spectrum and response (PLS, PCR), or the predicted class indicators (PLS-DA);
        /// null for PCA.
        /// </summary>
        public IReadOnlyList<double[]>? Predictions { get; }

        /// <summary>The predicted class of each spectrum (PLS-DA only); null otherwise.</summary>
        public IReadOnlyList<string>? Classes { get; }

        /// <summary>Scores per spectrum and component.</summary>
        public IReadOnlyList<double[]> Scores { get; }

        /// <summary>Hotelling's T² per spectrum.</summary>
        public IReadOnlyList<double> T2 { get; }

        /// <summary>Q residual per spectrum.</summary>
        public IReadOnlyList<double> Q { get; }

        /// <summary>Leverage per spectrum.</summary>
        public IReadOnlyList<double> Leverage { get; }

        /// <summary>The model's limit sets; the first is the default.</summary>
        public IReadOnlyList<LimitSet> LimitSets { get; }

        /// <summary>The default set's T² limits.</summary>
        public IReadOnlyList<ConfidenceLimit> T2Limits => LimitSets[0].T2Limits;

        /// <summary>The default set's Q limits.</summary>
        public IReadOnlyList<ConfidenceLimit> QLimits => LimitSets[0].QLimits;

        private LimitSet Set(string? limits)
        {
            if (limits == null) return LimitSets[0];
            foreach (var s in LimitSets)
            {
                if (s.Name == limits) return s;
            }

            throw new ArgumentException($"The model has no limit set '{limits}'.", nameof(limits));
        }

        private static double LimitAt(IReadOnlyList<ConfidenceLimit> limits, double? confidence)
        {
            if (confidence == null) return limits[0].Value;
            foreach (var l in limits)
            {
                if (l.Confidence == confidence.Value) return l.Value;
            }

            throw new ArgumentException($"The limit set has no limit at confidence {confidence}.", nameof(confidence));
        }

        /// <summary>T² divided by its limit: the lowest confidence level and the default set unless given.</summary>
        public double[] T2Reduced(double? confidence = null, string? limits = null)
        {
            double lim = LimitAt(Set(limits).T2Limits, confidence);
            return T2.Select(v => v / lim).ToArray();
        }

        /// <summary>Q divided by its limit: the lowest confidence level and the default set unless given.</summary>
        public double[] QReduced(double? confidence = null, string? limits = null)
        {
            double lim = LimitAt(Set(limits).QLimits, confidence);
            return Q.Select(v => lim > 0 ? v / lim : (v > 0 ? double.PositiveInfinity : 0.0)).ToArray();
        }

        /// <summary>True where T² or Q exceeds its limit.</summary>
        public bool[] IsOutlier(double? confidence = null, string? limits = null)
        {
            var t = T2Reduced(confidence, limits);
            var q = QReduced(confidence, limits);
            return t.Select((v, i) => v > 1 || q[i] > 1).ToArray();
        }
    }
}
