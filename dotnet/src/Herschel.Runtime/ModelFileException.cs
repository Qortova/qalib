using System;

namespace Herschel.Runtime
{
    /// <summary>Why a model file or an input was refused (model-format spec §11).</summary>
    public enum ModelErrorCode
    {
        /// <summary>Not a model file: bad prefix, invalid JSON, missing or ill-typed members, inconsistent shapes.</summary>
        Malformed,

        /// <summary>The SHA-256 digest does not match the content.</summary>
        HashMismatch,

        /// <summary>The file's major format version is not supported.</summary>
        UnsupportedVersion,

        /// <summary>An unknown step or model type.</summary>
        UnknownType,

        /// <summary>An unknown member inside axis, a step, model or limits.</summary>
        UnknownMember,

        /// <summary>Input spectra of the wrong length.</summary>
        ShapeMismatch,

        /// <summary>The input axis is missing or differs from the model's.</summary>
        AxisMismatch,

        /// <summary>NaN or infinite input values.</summary>
        NonFiniteInput,

        /// <summary>A non-constant spectrum with an MSC slope of exactly zero.</summary>
        DegenerateSpectrum,
    }

    /// <summary>A model file or its input was refused.</summary>
    public sealed class ModelFileException : Exception
    {
        /// <summary>Creates the exception.</summary>
        public ModelFileException(ModelErrorCode code, string message)
            : base($"{CodeName(code)}: {message}")
        {
            Code = code;
        }

        /// <summary>The error code.</summary>
        public ModelErrorCode Code { get; }

        /// <summary>The code as the spec writes it, for example <c>HASH_MISMATCH</c>.</summary>
        public string CodeText => CodeName(Code);

        /// <summary>The spec's name for a code.</summary>
        public static string CodeName(ModelErrorCode code)
        {
            switch (code)
            {
                case ModelErrorCode.Malformed: return "MALFORMED";
                case ModelErrorCode.HashMismatch: return "HASH_MISMATCH";
                case ModelErrorCode.UnsupportedVersion: return "UNSUPPORTED_VERSION";
                case ModelErrorCode.UnknownType: return "UNKNOWN_TYPE";
                case ModelErrorCode.UnknownMember: return "UNKNOWN_MEMBER";
                case ModelErrorCode.ShapeMismatch: return "SHAPE_MISMATCH";
                case ModelErrorCode.AxisMismatch: return "AXIS_MISMATCH";
                case ModelErrorCode.NonFiniteInput: return "NON_FINITE_INPUT";
                case ModelErrorCode.DegenerateSpectrum: return "DEGENERATE_SPECTRUM";
                default: return code.ToString();
            }
        }
    }
}
