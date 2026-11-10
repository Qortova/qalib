using System;
using Herschel.Runtime.Json;
using Xunit;

namespace Herschel.Runtime.Tests
{
    public class JsonParserTests
    {
        [Theory]
        [InlineData("{\"a\":1,\"a\":2}")]
        [InlineData("[1,]")]
        [InlineData("{\"a\":NaN}")]
        [InlineData("{\"a\":Infinity}")]
        [InlineData("01")]
        [InlineData("1.")]
        [InlineData("\"\\x\"")]
        [InlineData("\"tab\there\"")]
        [InlineData("// comment\n1")]
        [InlineData("1e400")]
        [InlineData("{} {}")]
        public void RefusesInvalidJson(string text)
        {
            Assert.Throws<FormatException>(() => JsonParser.Parse(text));
        }

        [Fact]
        public void ParsesNumbersExactlyAndKeepsIntegerness()
        {
            var v = JsonParser.Parse("[0.1, -2.5e-3, 17, 9007199254740993, 1.7976931348623157e308]");
            Assert.Equal(0.1, v.Items![0].Number);
            Assert.Equal(-2.5e-3, v.Items[1].Number);
            Assert.True(v.Items[2].IsInteger);
            Assert.False(v.Items[1].IsInteger);
            Assert.Equal(double.MaxValue, v.Items[4].Number);
        }

        [Fact]
        public void DecodesEscapes()
        {
            var v = JsonParser.Parse("\"a\\u00e9\\n\\\"b\\/\"");
            Assert.Equal("a\u00e9\n\"b/", v.Text);
        }
    }
}
