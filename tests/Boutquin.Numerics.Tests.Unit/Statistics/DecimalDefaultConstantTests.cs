// Copyright (c) 2026 Pierre G. Boutquin. All rights reserved.
//
//   Licensed under the Apache License, Version 2.0 (the "License").
//   You may not use this file except in compliance with the License.
//   You may obtain a copy of the License at
//
//       http://www.apache.org/licenses/LICENSE-2.0
//
//   Unless required by applicable law or agreed to in writing, software
//   distributed under the License is distributed on an "AS IS" BASIS,
//   WITHOUT WARRANTIES OR CONDITIONS OF ANY KIND, either express or implied.
//
//   See the License for the specific language governing permissions and
//   limitations under the License.
//

using System.Reflection;
using Boutquin.Numerics.Solvers;
using Boutquin.Numerics.Statistics;
using FluentAssertions;

namespace Boutquin.Numerics.Tests.Unit.Statistics;

/// <summary>
/// .NET 11 converts a double to the decimal nearest its binary value, so a default written as a double
/// literal is no longer the documented decimal. These tests hold every runtime to the documented value.
/// </summary>
public sealed class DecimalDefaultConstantTests
{
    private static readonly decimal[,] s_returns =
    {
        { 0.01m, 0.02m, -0.01m }, { -0.03m, 0.01m, 0.02m }, { 0.02m, -0.02m, 0.005m },
        { 0.015m, 0.005m, -0.02m }, { -0.01m, 0.03m, 0.01m }, { 0.004m, -0.007m, 0.012m },
    };

    [Fact]
    public void Ewma_DefaultDecay_IsExactly094()
        => new ExponentiallyWeightedCovarianceEstimator<decimal>().Estimate(s_returns)
            .Should().BeEquivalentTo(new ExponentiallyWeightedCovarianceEstimator<decimal>(0.94m).Estimate(s_returns));

    [Theory]
    [InlineData(typeof(DenoisedCovarianceEstimator<decimal>), "s_shrinkageIntensity", "0.1")]
    [InlineData(typeof(NelderMeadMinimizer<decimal>), "s_defaultInitialStepFactor", "0.05")]
    [InlineData(typeof(NelderMeadMinimizer<decimal>), "s_defaultTol", "0.00000001")]
    public void StaticDefaults_AreExactDecimals(Type type, string field, string expected)
        => type.GetField(field, BindingFlags.NonPublic | BindingFlags.Static)!.GetValue(null)
            .Should().Be(decimal.Parse(expected, System.Globalization.CultureInfo.InvariantCulture));

    [Fact]
    public void DoublySparse_DefaultThreshold_IsExactly01()
    {
        var fields = typeof(DoublySparseEstimator<decimal>).GetFields(BindingFlags.NonPublic | BindingFlags.Instance)
            .Where(f => f.FieldType == typeof(decimal)).ToArray();
        fields.Should().ContainSingle();
        fields[0].GetValue(new DoublySparseEstimator<decimal>()).Should().Be(0.1m);
        fields[0].GetValue(new DoublySparseEstimator<decimal>(null)).Should().Be(0.1m);
    }

    [Fact]
    public void LowerTailDependence_DefaultQuantiles_AreExactDecimals()
        => typeof(LowerTailDependence<decimal>).GetField("s_defaultQuantiles", BindingFlags.NonPublic | BindingFlags.Static)!
            .GetValue(null).Should().BeEquivalentTo(new[] { 0.05m, 0.10m, 0.15m, 0.20m });

    [Theory]
    [InlineData(0.94, "0.94")]
    [InlineData(0.1, "0.1")]
    [InlineData(0.05, "0.05")]
    [InlineData(0.15, "0.15")]
    [InlineData(0.2, "0.2")]
    [InlineData(1e-8, "0.00000001")]
    public void BinaryTypes_GetTheSameDefaultsAsBefore(double literal, string text)
    {
        var value = decimal.Parse(text, System.Globalization.CultureInfo.InvariantCulture);
        double.CreateChecked(value).Should().Be(literal);
        float.CreateChecked(value).Should().Be(float.CreateChecked(literal));
        Half.CreateChecked(value).Should().Be(Half.CreateChecked(literal));
    }
}
