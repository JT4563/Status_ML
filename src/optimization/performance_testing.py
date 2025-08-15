import time
import numpy as np
import pandas as pd
from typing import Any, Dict, List, Tuple, Callable
import concurrent.futures
import psutil
import threading
import logging
from memory_profiler import profile
import matplotlib.pyplot as plt
import seaborn as sns

logger = logging.getLogger(__name__)

class LatencyTester:
    def __init__(self):
        self.results = {}
        
    def measure_prediction_latency(self, model: Any, X_test: pd.DataFrame, 
                                 n_runs: int = 100, warmup_runs: int = 10) -> Dict[str, float]:
        
        logger.info(f"Measuring prediction latency with {n_runs} runs (+ {warmup_runs} warmup)")
        
        X_sample = X_test.iloc[:1]
        
        for _ in range(warmup_runs):
            _ = model.predict(X_sample)
        
        single_latencies = []
        for _ in range(n_runs):
            start_time = time.time()
            _ = model.predict(X_sample)
            end_time = time.time()
            single_latencies.append((end_time - start_time) * 1000)
        
        batch_sizes = [1, 10, 50, 100, 500, 1000]
        batch_latencies = {}
        
        for batch_size in batch_sizes:
            if batch_size <= len(X_test):
                X_batch = X_test.iloc[:batch_size]
                batch_times = []
                
                for _ in range(min(n_runs, 50)):
                    start_time = time.time()
                    _ = model.predict(X_batch)
                    end_time = time.time()
                    batch_times.append((end_time - start_time) * 1000)
                
                batch_latencies[batch_size] = {
                    'mean_ms': np.mean(batch_times),
                    'std_ms': np.std(batch_times),
                    'p95_ms': np.percentile(batch_times, 95),
                    'p99_ms': np.percentile(batch_times, 99),
                    'throughput_per_sec': batch_size / (np.mean(batch_times) / 1000)
                }
        
        results = {
            'single_prediction': {
                'mean_ms': np.mean(single_latencies),
                'std_ms': np.std(single_latencies),
                'min_ms': np.min(single_latencies),
                'max_ms': np.max(single_latencies),
                'p50_ms': np.percentile(single_latencies, 50),
                'p95_ms': np.percentile(single_latencies, 95),
                'p99_ms': np.percentile(single_latencies, 99)
            },
            'batch_predictions': batch_latencies
        }
        
        self.results['latency'] = results
        
        logger.info(f"Single prediction latency: {results['single_prediction']['mean_ms']:.2f}ms (±{results['single_prediction']['std_ms']:.2f})")
        logger.info(f"P95 latency: {results['single_prediction']['p95_ms']:.2f}ms")
        
        return results
    
    def measure_training_time(self, model: Any, X_train: pd.DataFrame, y_train: pd.Series,
                            n_runs: int = 5) -> Dict[str, float]:
        
        logger.info(f"Measuring training time with {n_runs} runs")
        
        training_times = []
        
        for run in range(n_runs):
            model_copy = type(model)(**model.get_params())
            
            start_time = time.time()
            model_copy.fit(X_train, y_train)
            end_time = time.time()
            
            training_times.append(end_time - start_time)
            logger.info(f"Run {run + 1}: {training_times[-1]:.2f}s")
        
        results = {
            'mean_seconds': np.mean(training_times),
            'std_seconds': np.std(training_times),
            'min_seconds': np.min(training_times),
            'max_seconds': np.max(training_times)
        }
        
        self.results['training_time'] = results
        
        logger.info(f"Average training time: {results['mean_seconds']:.2f}s (±{results['std_seconds']:.2f})")
        
        return results
    
    def stress_test(self, model: Any, X_test: pd.DataFrame, 
                   duration_seconds: int = 60, concurrent_requests: int = 10) -> Dict[str, Any]:
        
        logger.info(f"Running stress test for {duration_seconds}s with {concurrent_requests} concurrent requests")
        
        results = {
            'total_requests': 0,
            'successful_requests': 0,
            'failed_requests': 0,
            'latencies': [],
            'errors': [],
            'timestamps': []
        }
        
        X_sample = X_test.iloc[:1]
        start_time = time.time()
        
        def make_prediction():
            request_start = time.time()
            try:
                _ = model.predict(X_sample)
                request_end = time.time()
                return True, (request_end - request_start) * 1000, request_start
            except Exception as e:
                request_end = time.time()
                return False, 0, request_start
        
        with concurrent.futures.ThreadPoolExecutor(max_workers=concurrent_requests) as executor:
            futures = []
            
            while time.time() - start_time < duration_seconds:
                future = executor.submit(make_prediction)
                futures.append(future)
                time.sleep(0.01)
            
            for future in concurrent.futures.as_completed(futures):
                success, latency, timestamp = future.result()
                results['total_requests'] += 1
                results['timestamps'].append(timestamp - start_time)
                
                if success:
                    results['successful_requests'] += 1
                    results['latencies'].append(latency)
                else:
                    results['failed_requests'] += 1
        
        if results['latencies']:
            results['latency_stats'] = {
                'mean_ms': np.mean(results['latencies']),
                'std_ms': np.std(results['latencies']),
                'p95_ms': np.percentile(results['latencies'], 95),
                'p99_ms': np.percentile(results['latencies'], 99)
            }
        
        results['success_rate'] = results['successful_requests'] / results['total_requests'] if results['total_requests'] > 0 else 0
        results['throughput_rps'] = results['successful_requests'] / duration_seconds
        
        self.results['stress_test'] = results
        
        logger.info(f"Stress test completed: {results['successful_requests']}/{results['total_requests']} successful")
        logger.info(f"Throughput: {results['throughput_rps']:.2f} RPS")
        logger.info(f"Success rate: {results['success_rate']:.2%}")
        
        return results

class ThroughputTester:
    def __init__(self):
        self.results = {}
    
    def measure_throughput(self, model: Any, X_test: pd.DataFrame, 
                          test_duration: int = 30) -> Dict[str, float]:
        
        logger.info(f"Measuring throughput for {test_duration} seconds")
        
        predictions_count = 0
        start_time = time.time()
        
        while time.time() - start_time < test_duration:
            batch_size = min(100, len(X_test))
            X_batch = X_test.iloc[:batch_size]
            
            _ = model.predict(X_batch)
            predictions_count += batch_size
        
        actual_duration = time.time() - start_time
        throughput = predictions_count / actual_duration
        
        results = {
            'predictions_per_second': throughput,
            'total_predictions': predictions_count,
            'actual_duration': actual_duration
        }
        
        self.results['throughput'] = results
        
        logger.info(f"Throughput: {throughput:.2f} predictions/second")
        
        return results
    
    def concurrent_throughput_test(self, model: Any, X_test: pd.DataFrame,
                                 num_workers: int = 4, test_duration: int = 30) -> Dict[str, Any]:
        
        logger.info(f"Testing concurrent throughput with {num_workers} workers for {test_duration}s")
        
        results = {'workers': [], 'total_predictions': 0}
        
        def worker_task(worker_id: int):
            predictions = 0
            start_time = time.time()
            
            while time.time() - start_time < test_duration:
                batch_size = min(50, len(X_test))
                X_batch = X_test.iloc[:batch_size]
                
                try:
                    _ = model.predict(X_batch)
                    predictions += batch_size
                except Exception as e:
                    logger.error(f"Worker {worker_id} error: {e}")
            
            return predictions
        
        with concurrent.futures.ThreadPoolExecutor(max_workers=num_workers) as executor:
            futures = [executor.submit(worker_task, i) for i in range(num_workers)]
            
            for i, future in enumerate(concurrent.futures.as_completed(futures)):
                worker_predictions = future.result()
                results['workers'].append({
                    'worker_id': i,
                    'predictions': worker_predictions,
                    'throughput': worker_predictions / test_duration
                })
                results['total_predictions'] += worker_predictions
        
        results['total_throughput'] = results['total_predictions'] / test_duration
        results['avg_worker_throughput'] = np.mean([w['throughput'] for w in results['workers']])
        
        self.results['concurrent_throughput'] = results
        
        logger.info(f"Concurrent throughput: {results['total_throughput']:.2f} predictions/second")
        
        return results

class MemoryProfiler:
    def __init__(self):
        self.results = {}
    
    def measure_memory_usage(self, model: Any, X_test: pd.DataFrame) -> Dict[str, float]:
        
        logger.info("Measuring memory usage during prediction")
        
        process = psutil.Process()
        
        memory_before = process.memory_info().rss / 1024 / 1024
        
        _ = model.predict(X_test)
        
        memory_after = process.memory_info().rss / 1024 / 1024
        memory_peak = process.memory_info().peak_wss / 1024 / 1024 if hasattr(process.memory_info(), 'peak_wss') else memory_after
        
        results = {
            'memory_before_mb': memory_before,
            'memory_after_mb': memory_after,
            'memory_peak_mb': memory_peak,
            'memory_used_mb': memory_after - memory_before
        }
        
        self.results['memory'] = results
        
        logger.info(f"Memory usage: {results['memory_used_mb']:.2f} MB")
        
        return results
    
    def profile_memory_over_time(self, model: Any, X_test: pd.DataFrame,
                               n_predictions: int = 100) -> Dict[str, List[float]]:
        
        logger.info(f"Profiling memory usage over {n_predictions} predictions")
        
        memory_usage = []
        timestamps = []
        
        process = psutil.Process()
        
        for i in range(n_predictions):
            start_time = time.time()
            
            batch_size = min(10, len(X_test))
            X_batch = X_test.iloc[:batch_size]
            
            _ = model.predict(X_batch)
            
            memory_usage.append(process.memory_info().rss / 1024 / 1024)
            timestamps.append(time.time() - start_time)
            
            if i % 20 == 0:
                logger.info(f"Prediction {i}: {memory_usage[-1]:.2f} MB")
        
        results = {
            'memory_usage_mb': memory_usage,
            'timestamps': timestamps,
            'max_memory_mb': max(memory_usage),
            'min_memory_mb': min(memory_usage),
            'avg_memory_mb': np.mean(memory_usage)
        }
        
        self.results['memory_profile'] = results
        
        return results

class PerformanceBenchmark:
    def __init__(self):
        self.latency_tester = LatencyTester()
        self.throughput_tester = ThroughputTester()
        self.memory_profiler = MemoryProfiler()
        
    def run_comprehensive_benchmark(self, model: Any, X_train: pd.DataFrame, 
                                  y_train: pd.Series, X_test: pd.DataFrame,
                                  benchmark_config: Dict[str, Any] = None) -> Dict[str, Any]:
        
        if benchmark_config is None:
            benchmark_config = {
                'latency_runs': 100,
                'throughput_duration': 30,
                'stress_test_duration': 60,
                'concurrent_workers': 4,
                'memory_predictions': 100
            }
        
        logger.info("Starting comprehensive performance benchmark...")
        
        all_results = {}
        
        logger.info("1. Measuring prediction latency...")
        latency_results = self.latency_tester.measure_prediction_latency(
            model, X_test, n_runs=benchmark_config['latency_runs']
        )
        all_results['latency'] = latency_results
        
        logger.info("2. Measuring training time...")
        training_results = self.latency_tester.measure_training_time(
            model, X_train, y_train
        )
        all_results['training'] = training_results
        
        logger.info("3. Measuring throughput...")
        throughput_results = self.throughput_tester.measure_throughput(
            model, X_test, test_duration=benchmark_config['throughput_duration']
        )
        all_results['throughput'] = throughput_results
        
        logger.info("4. Testing concurrent throughput...")
        concurrent_results = self.throughput_tester.concurrent_throughput_test(
            model, X_test, num_workers=benchmark_config['concurrent_workers'],
            test_duration=benchmark_config['throughput_duration']
        )
        all_results['concurrent_throughput'] = concurrent_results
        
        logger.info("5. Profiling memory usage...")
        memory_results = self.memory_profiler.measure_memory_usage(model, X_test)
        all_results['memory'] = memory_results
        
        logger.info("6. Running stress test...")
        stress_results = self.latency_tester.stress_test(
            model, X_test, duration_seconds=benchmark_config['stress_test_duration']
        )
        all_results['stress_test'] = stress_results
        
        performance_score = self._calculate_performance_score(all_results)
        all_results['performance_score'] = performance_score
        
        logger.info(f"Benchmark completed. Performance score: {performance_score:.2f}/100")
        
        return all_results
    
    def _calculate_performance_score(self, results: Dict[str, Any]) -> float:
        
        score = 0
        max_score = 100
        
        if 'latency' in results:
            latency_ms = results['latency']['single_prediction']['mean_ms']
            if latency_ms < 1:
                score += 30
            elif latency_ms < 10:
                score += 25
            elif latency_ms < 100:
                score += 15
            elif latency_ms < 1000:
                score += 5
        
        if 'throughput' in results:
            throughput = results['throughput']['predictions_per_second']
            if throughput > 1000:
                score += 25
            elif throughput > 100:
                score += 20
            elif throughput > 10:
                score += 15
            elif throughput > 1:
                score += 10
        
        if 'memory' in results:
            memory_mb = results['memory']['memory_used_mb']
            if memory_mb < 50:
                score += 20
            elif memory_mb < 200:
                score += 15
            elif memory_mb < 500:
                score += 10
            elif memory_mb < 1000:
                score += 5
        
        if 'stress_test' in results:
            success_rate = results['stress_test']['success_rate']
            if success_rate > 0.99:
                score += 25
            elif success_rate > 0.95:
                score += 20
            elif success_rate > 0.90:
                score += 15
            elif success_rate > 0.80:
                score += 10
        
        return min(score, max_score)
    
    def compare_models(self, models: Dict[str, Any], X_train: pd.DataFrame,
                      y_train: pd.Series, X_test: pd.DataFrame) -> pd.DataFrame:
        
        logger.info(f"Comparing performance of {len(models)} models...")
        
        comparison_results = []
        
        for model_name, model in models.items():
            logger.info(f"Benchmarking {model_name}...")
            
            try:
                results = self.run_comprehensive_benchmark(model, X_train, y_train, X_test)
                
                comparison_results.append({
                    'model': model_name,
                    'latency_ms': results['latency']['single_prediction']['mean_ms'],
                    'p95_latency_ms': results['latency']['single_prediction']['p95_ms'],
                    'throughput_rps': results['throughput']['predictions_per_second'],
                    'memory_mb': results['memory']['memory_used_mb'],
                    'training_time_s': results['training']['mean_seconds'],
                    'stress_success_rate': results['stress_test']['success_rate'],
                    'performance_score': results['performance_score']
                })
                
            except Exception as e:
                logger.error(f"Failed to benchmark {model_name}: {e}")
                comparison_results.append({
                    'model': model_name,
                    'latency_ms': np.inf,
                    'p95_latency_ms': np.inf,
                    'throughput_rps': 0,
                    'memory_mb': np.inf,
                    'training_time_s': np.inf,
                    'stress_success_rate': 0,
                    'performance_score': 0
                })
        
        comparison_df = pd.DataFrame(comparison_results)
        comparison_df = comparison_df.sort_values('performance_score', ascending=False)
        
        logger.info("Model performance comparison:")
        logger.info(comparison_df.to_string(index=False))
        
        return comparison_df
    
    def generate_performance_report(self, results: Dict[str, Any], output_path: str = "performance_report.txt"):
        
        with open(output_path, 'w') as f:
            f.write("=== PERFORMANCE BENCHMARK REPORT ===\n\n")
            
            if 'latency' in results:
                f.write("LATENCY METRICS:\n")
                latency = results['latency']['single_prediction']
                f.write(f"  Mean: {latency['mean_ms']:.2f}ms\n")
                f.write(f"  P95: {latency['p95_ms']:.2f}ms\n")
                f.write(f"  P99: {latency['p99_ms']:.2f}ms\n\n")
            
            if 'throughput' in results:
                f.write("THROUGHPUT METRICS:\n")
                f.write(f"  Predictions/sec: {results['throughput']['predictions_per_second']:.2f}\n\n")
            
            if 'memory' in results:
                f.write("MEMORY METRICS:\n")
                f.write(f"  Memory used: {results['memory']['memory_used_mb']:.2f} MB\n\n")
            
            if 'stress_test' in results:
                f.write("STRESS TEST RESULTS:\n")
                stress = results['stress_test']
                f.write(f"  Success rate: {stress['success_rate']:.2%}\n")
                f.write(f"  Total requests: {stress['total_requests']}\n")
                f.write(f"  Throughput: {stress['throughput_rps']:.2f} RPS\n\n")
            
            f.write(f"OVERALL PERFORMANCE SCORE: {results['performance_score']:.2f}/100\n")
        
        logger.info(f"Performance report saved to {output_path}")
        
        return output_path
