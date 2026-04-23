using System.Diagnostics;
using System.Reflection;
using System.Runtime.InteropServices;
using Hybridizer.Runtime.CUDAImports;

namespace StrategyBacktest
{
    class Program
    {
        const int SHORT_MA_MIN = 2;
        const int SHORT_MA_MAX = 200;
        const int LONG_MA_MIN = 5;
        const int LONG_MA_MAX = 400;

        static readonly int ShortRange = SHORT_MA_MAX - SHORT_MA_MIN + 1;
        static readonly int LongRange = LONG_MA_MAX - LONG_MA_MIN + 1;
        static readonly int TotalCombinations = ShortRange * LongRange;

        static void Main(string[] args)
        {
            float[] prices = PriceDataLoader.LoadPrices(args, LONG_MA_MAX + 10);
            int N = prices.Length;

            Console.WriteLine($"Loaded {N} price data points");
            Console.WriteLine($"Parameter sweep: short MA [{SHORT_MA_MIN}..{SHORT_MA_MAX}], long MA [{LONG_MA_MIN}..{LONG_MA_MAX}]");
            Console.WriteLine($"Total combinations: {TotalCombinations}");
            Console.WriteLine();

            float[] returns = new float[TotalCombinations];


            // Warmup
            var wrapper = CreateGpuWrapper();
            wrapper.BacktestAll(prices, N, returns, SHORT_MA_MIN, ShortRange, LONG_MA_MIN, LongRange);

            Console.WriteLine("    done");

            // Benchmark
            Console.Write("Running benchmark...                   ");
            var sw = Stopwatch.StartNew();

            wrapper.BacktestAll(prices, N, returns, SHORT_MA_MIN, ShortRange, LONG_MA_MIN, LongRange);

            sw.Stop();
            Console.WriteLine($"{sw.ElapsedMilliseconds,8} ms");

            FindBestStrategy(returns);

            string heatmapPath = "strategy_heatmap.png";
            HeatmapGenerator.GeneratePng(returns, heatmapPath,
                SHORT_MA_MIN, SHORT_MA_MAX, ShortRange,
                LONG_MA_MIN, LONG_MA_MAX, LongRange);
            Console.WriteLine($"\nHeatmap saved to: {heatmapPath}");

            Console.WriteLine("\nDONE");
        }

        // =================================================================
        //  GPU wrapper initialization
        // =================================================================
        static dynamic CreateGpuWrapper()
        {
            cudaDeviceProp prop;
            cuda.GetDeviceProperties(out prop, 0);
            Console.WriteLine($"GPU: {new string(prop.name).TrimEnd('\0')}");

            var exeDir = new FileInfo(Assembly.GetExecutingAssembly().Location).Directory!.FullName;
            var satellite = Directory.GetFiles(exeDir, "*_CUDA.dll").First();
            HybRunner runner = HybRunner.Cuda(satellite)
                .SetDistrib(16 * prop.multiProcessorCount, 256);
            return runner.Wrap(new Program());
        }

        // =================================================================
        //  Core backtest — iterates over all parameter combinations
        // =================================================================
        [EntryPoint]
        public static void BacktestAll(
            float[] prices, int priceCount,
            float[] returns,
            int shortMaMin, int shortRange,
            int longMaMin, int longRange)
        {
            int total = shortRange * longRange;
            Parallel.For(0, total, (idx) =>
            {
                int si = idx / longRange;
                int li = idx % longRange;
                int shortPeriod = shortMaMin + si;
                int longPeriod = longMaMin + li;

                if (shortPeriod >= longPeriod)
                    returns[idx] = 0.0f;
                else
                    returns[idx] = RunBacktest(prices, priceCount, shortPeriod, longPeriod);
            });
        }

        // =================================================================
        //  Single backtest for one (shortMA, longMA) parameter combination
        // =================================================================
        [Kernel]
        public static float RunBacktest(float[] prices, int priceCount, int shortPeriod, int longPeriod)
        {
            float equity = 10000.0f;
            float shares = 0.0f;
            int inPosition = 0;  // 0 = flat, 1 = long
            float prevShortMA = 0.0f;
            float prevLongMA = 0.0f;
            int hasPrev = 0;

            for (int d = longPeriod - 1; d < priceCount; d++)
            {
                // Compute short MA (naive O(shortPeriod) sum)
                float shortSum = 0.0f;
                for (int k = d - shortPeriod + 1; k <= d; k++)
                    shortSum += prices[k];
                float shortMA = shortSum / shortPeriod;

                // Compute long MA (naive O(longPeriod) sum)
                float longSum = 0.0f;
                for (int k = d - longPeriod + 1; k <= d; k++)
                    longSum += prices[k];
                float longMA = longSum / longPeriod;

                if (hasPrev == 1)
                {
                    // Golden cross -> buy
                    if (prevShortMA <= prevLongMA && shortMA > longMA && inPosition == 0)
                    {
                        shares = equity / prices[d];
                        equity = 0.0f;
                        inPosition = 1;
                    }
                    // Death cross -> sell
                    else if (prevShortMA >= prevLongMA && shortMA < longMA && inPosition == 1)
                    {
                        equity = shares * prices[d];
                        shares = 0.0f;
                        inPosition = 0;
                    }
                }

                prevShortMA = shortMA;
                prevLongMA = longMA;
                hasPrev = 1;
            }

            if (inPosition == 1)
                equity = shares * prices[priceCount - 1];

            return (equity - 10000.0f) / 100.0f;
        }

        static void FindBestStrategy(float[] returns)
        {
            float bestReturn = float.MinValue;
            int bestShort = 0, bestLong = 0;
            float worstReturn = float.MaxValue;
            int worstShort = 0, worstLong = 0;

            for (int si = 0; si < ShortRange; si++)
            {
                for (int li = 0; li < LongRange; li++)
                {
                    int shortP = SHORT_MA_MIN + si;
                    int longP = LONG_MA_MIN + li;
                    if (shortP >= longP) continue;

                    int idx = si * LongRange + li;
                    if (returns[idx] > bestReturn) { bestReturn = returns[idx]; bestShort = shortP; bestLong = longP; }
                    if (returns[idx] < worstReturn) { worstReturn = returns[idx]; worstShort = shortP; worstLong = longP; }
                }
            }

            Console.WriteLine();
            Console.WriteLine($"  Best strategy:  MA({bestShort},{bestLong}) -> {bestReturn:+0.00;-0.00}% return");
            Console.WriteLine($"  Worst strategy: MA({worstShort},{worstLong}) -> {worstReturn:+0.00;-0.00}% return");
        }
    }
}
