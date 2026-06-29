using Microsoft.ML;
using Microsoft.ML.Data;

var builder = WebApplication.CreateBuilder(args);
builder.Services.AddSingleton<SavingsPredictionService>();

var app = builder.Build();

app.MapPost("/api/ml/suggestions", (SavingsInput input, SavingsPredictionService service) =>
{
    var prediction = service.Predict(input);
    var tips = new List<string>();

    if (input.LeisureExpenses > input.Income * 0.15m)
    {
        tips.Add("Reduzir gastos com lazer para no maximo 15% da renda.");
    }

    if (input.FoodExpenses > input.Income * 0.20m)
    {
        tips.Add("Revisar despesas com alimentacao e compras recorrentes.");
    }

    if (prediction.SuggestedSavings > 0)
    {
        tips.Add($"Reserva potencial estimada: R$ {prediction.SuggestedSavings:N2}.");
    }

    return Results.Ok(new
    {
        prediction.SuggestedSavings,
        Tips = tips
    });
});

app.Run();

public sealed record SavingsInput(decimal Income, decimal FixedExpenses, decimal FoodExpenses, decimal LeisureExpenses);

public sealed class SavingsPrediction
{
    [ColumnName("Score")]
    public float SuggestedSavings { get; set; }
}

public sealed class SavingsTrainingRow
{
    public float Income { get; set; }
    public float FixedExpenses { get; set; }
    public float FoodExpenses { get; set; }
    public float LeisureExpenses { get; set; }
    public float Label { get; set; }
}

public sealed class SavingsPredictionService
{
    private readonly PredictionEngine<SavingsTrainingRow, SavingsPrediction> predictionEngine;

    public SavingsPredictionService()
    {
        var mlContext = new MLContext(seed: 1);
        var trainingData = mlContext.Data.LoadFromEnumerable(new[]
        {
            new SavingsTrainingRow { Income = 6500, FixedExpenses = 2200, FoodExpenses = 1100, LeisureExpenses = 600, Label = 1200 },
            new SavingsTrainingRow { Income = 4800, FixedExpenses = 1900, FoodExpenses = 900, LeisureExpenses = 450, Label = 700 },
            new SavingsTrainingRow { Income = 8200, FixedExpenses = 3200, FoodExpenses = 1200, LeisureExpenses = 1000, Label = 1800 },
            new SavingsTrainingRow { Income = 3500, FixedExpenses = 1700, FoodExpenses = 850, LeisureExpenses = 300, Label = 400 }
        });

        var pipeline = mlContext.Transforms.Concatenate("Features",
                nameof(SavingsTrainingRow.Income),
                nameof(SavingsTrainingRow.FixedExpenses),
                nameof(SavingsTrainingRow.FoodExpenses),
                nameof(SavingsTrainingRow.LeisureExpenses))
            .Append(mlContext.Regression.Trainers.FastTree());

        var model = pipeline.Fit(trainingData);
        predictionEngine = mlContext.Model.CreatePredictionEngine<SavingsTrainingRow, SavingsPrediction>(model);
    }

    public SavingsPrediction Predict(SavingsInput input) =>
        predictionEngine.Predict(new SavingsTrainingRow
        {
            Income = (float)input.Income,
            FixedExpenses = (float)input.FixedExpenses,
            FoodExpenses = (float)input.FoodExpenses,
            LeisureExpenses = (float)input.LeisureExpenses
        });
}
