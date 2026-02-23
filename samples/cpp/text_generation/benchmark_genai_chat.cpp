// Copyright (C) 2023-2025 Intel Corporation
// SPDX-License-Identifier: Apache-2.0

#include "openvino/genai/llm_pipeline.hpp"
#include <cxxopts.hpp>
#include <csignal>
#include <atomic>
#include <chrono>
#include <thread>
#include <iomanip>
#include <iostream>
#include "read_prompt_from_file.h"

// Global flag to handle Ctrl+C
std::atomic<bool> keep_running{true};

void signal_handler(int signal) {
    if (signal == SIGINT) {
        keep_running = false;
     std::cout << "\nCtrl+C detected. Exiting...\n";
    }
}

int main(int argc, char* argv[]) try {
    // Set up signal handler for Ctrl+C
    std::signal(SIGINT, signal_handler);

    cxxopts::Options options("benchmark_genai_chat", "Benchmark tool for chat-based LLM inference");

    options.add_options()
    ("m,model", "Path to model and tokenizers base directory", cxxopts::value<std::string>())
    ("p,prompt", "Initial user prompt", cxxopts::value<std::string>()->default_value(""))
    ("pf,prompt_file", "Read prompt from file", cxxopts::value<std::string>())
    ("nw,num_warmup", "Number of warmup iterations", cxxopts::value<size_t>()->default_value(std::to_string(1)))
    ("n,num_iter", "Number of iterations", cxxopts::value<size_t>()->default_value(std::to_string(3)))
    ("mt,max_new_tokens", "Maximal number of new tokens", cxxopts::value<size_t>()->default_value(std::to_string(100)))
    ("d,device", "Device to run inference on", cxxopts::value<std::string>()->default_value("CPU"))
    ("cache_dir", "Cache directory for compiled models", cxxopts::value<std::string>()->default_value(""))
    ("interactive", "Enable interactive chat mode", cxxopts::value<bool>()->default_value("false"))
    ("system_prompt", "System prompt for chat", cxxopts::value<std::string>()->default_value("You are a helpful AI assistant."))
    ("h,help", "Print usage");

    cxxopts::ParseResult result;
    try {
        result = options.parse(argc, argv);
    } catch (const cxxopts::exceptions::exception& e) {
        std::cout << e.what() << "\n\n";
        std::cout << options.help() << std::endl;
        return EXIT_FAILURE;
    }

    if (result.count("help")) {
        std::cout << options.help() << std::endl;
        return EXIT_SUCCESS;
    }

    std::string prompt;
    if (result.count("prompt") && result.count("prompt_file")) {
        std::cout << "Prompt and prompt file should not exist together!" << std::endl;
        return EXIT_FAILURE;
    } 
    else {
        if (result.count("prompt_file")) {
            prompt = utils::read_prompt(result["prompt_file"].as<std::string>());
        } 
        else 
        {
             prompt = result["prompt"].as<std::string>().empty() ? "Hello! How are you?" : result["prompt"].as<std::string>();
        }
    }
    if (prompt.empty()) {
          std::cout << "Prompt is empty!" << std::endl;
        return EXIT_FAILURE;
    }

    const std::string models_path = result["model"].as<std::string>();
    std::string device = result["device"].as<std::string>();
    std::string cache_dir = result["cache_dir"].as<std::string>();
    std::string system_prompt = result["system_prompt"].as<std::string>();
    size_t num_warmup = result["num_warmup"].as<size_t>();
    size_t num_iter = result["num_iter"].as<size_t>();
    bool interactive = result["interactive"].as<bool>();

    ov::genai::GenerationConfig config;
    config.max_new_tokens = result["max_new_tokens"].as<size_t>();
    config.apply_chat_template = true;  // Enable chat template

    ov::genai::SchedulerConfig scheduler_config;
    scheduler_config.enable_prefix_caching = false;
    scheduler_config.max_num_batched_tokens = std::numeric_limits<std::size_t>::max();

    std::cout << ov::get_openvino_version() << std::endl;

    std::unique_ptr<ov::genai::LLMPipeline> pipe;
    
    // Prepare pipeline configuration
    ov::AnyMap pipeline_config;
    if (!cache_dir.empty()) {
        pipeline_config["CACHE_DIR"] = cache_dir;
        std::cout << "Using CACHE_DIR: " << cache_dir << std::endl;
    }
    
    if (device == "NPU") {
        pipe = std::make_unique<ov::genai::LLMPipeline>(models_path, device, pipeline_config);
    } else {
        pipe = std::make_unique<ov::genai::LLMPipeline>(models_path, device, pipeline_config);
    }

    std::cout << "Model loaded successfully!" << std::endl;

    if (interactive) {
        // Interactive chat mode
        std::cout << "\n========================================" << std::endl;
        std::cout << "Interactive Chat Mode (Press Ctrl+C to exit)" << std::endl;
        std::cout << "========================================\n" << std::endl;
        std::cout << "System: " << system_prompt << "\n" << std::endl;

        while (keep_running) {
            std::cout << "User: ";
            std::string user_input;
            if (!std::getline(std::cin, user_input) || user_input.empty()) {
                if (!keep_running) break;
                continue;
            }

            auto start_time = std::chrono::high_resolution_clock::now();
            
            try {
                ov::genai::DecodedResults response = pipe->generate(user_input, config);
                ov::genai::PerfMetrics metrics = response.perf_metrics;
    
                auto end_time = std::chrono::high_resolution_clock::now();
                auto duration = std::chrono::duration_cast<std::chrono::milliseconds>(end_time - start_time);

                std::cout << "Assistant: " << response.texts[0] << std::endl;
                std::cout << "\n[Generated in " << duration.count() << " ms, " 
                    << response.perf_metrics.get_num_generated_tokens() << " tokens, "
                    << std::fixed << std::setprecision(2) 
                    << response.perf_metrics.get_throughput().mean << " tokens/s]\n" << std::endl;

                std::cout << "LLM Load time: " << metrics.get_load_time() << " ms" << std::endl;
                std::cout << "Generate time: " << metrics.get_generate_duration().mean << " ± "
                    << metrics.get_generate_duration().std << " ms" << std::endl;
                std::cout << "Tokenization time: " << metrics.get_tokenization_duration().mean << " ± "
                    << metrics.get_tokenization_duration().std << " ms" << std::endl;
                std::cout << "Detokenization time: " << metrics.get_detokenization_duration().mean << " ± "
                    << metrics.get_detokenization_duration().std << " ms" << std::endl;
                std::cout << "TTFT: " << metrics.get_ttft().mean << " ± "
                    << metrics.get_ttft().std << " ms" << std::endl;
                std::cout << "TPOT: " << metrics.get_tpot().mean << " ± "
                    << metrics.get_tpot().std << " ms/token" << std::endl;
                std::cout << "Throughput: " << metrics.get_throughput().mean << " ± "
                    << metrics.get_throughput().std << " tokens/s" << std::endl;
                std::cout << "========================================\n" << std::endl;
            } catch (const std::exception& e) {
                std::cerr << "Error during generation: " << e.what() << std::endl;
            }
        }
    } else {
        // Benchmark mode
        std::cout << "\n========================================" << std::endl;
        std::cout << "Benchmark Mode" << std::endl;
        std::cout << "========================================\n" << std::endl;

        auto input_data = pipe->get_tokenizer().encode(prompt);
        size_t prompt_token_size = input_data.input_ids.get_shape()[1];
        std::cout << "Prompt: \"" << prompt << "\"" << std::endl;
        std::cout << "Prompt token size: " << prompt_token_size << std::endl;

        // Warmup
        std::cout << "\nRunning " << num_warmup << " warmup iteration(s)..." << std::endl;
        for (size_t i = 0; i < num_warmup; i++) {
            pipe->generate(prompt, config);
        }

        // Benchmark iterations
        std::cout << "Running " << num_iter << " benchmark iteration(s)..." << std::endl;
        ov::genai::DecodedResults res = pipe->generate(prompt, config);
        ov::genai::PerfMetrics metrics = res.perf_metrics;
        
        for (size_t i = 0; i < num_iter - 1; i++) {
            res = pipe->generate(prompt, config);
            metrics = metrics + res.perf_metrics;
        }

        // Print results
        std::cout << "\n========================================" << std::endl;
        std::cout << "Benchmark Results" << std::endl;
        std::cout << "========================================" << std::endl;
        std::cout << std::fixed << std::setprecision(2);
        std::cout << "Output token size: " << res.perf_metrics.get_num_generated_tokens() << std::endl;
        std::cout << "LLM Load time: " << metrics.get_load_time() << " ms" << std::endl;
        std::cout << "Generate time: " << metrics.get_generate_duration().mean << " ± " 
                  << metrics.get_generate_duration().std << " ms" << std::endl;
        std::cout << "Tokenization time: " << metrics.get_tokenization_duration().mean << " ± " 
          << metrics.get_tokenization_duration().std << " ms" << std::endl;
        std::cout << "Detokenization time: " << metrics.get_detokenization_duration().mean << " ± " 
         << metrics.get_detokenization_duration().std << " ms" << std::endl;
        std::cout << "TTFT: " << metrics.get_ttft().mean << " ± " 
               << metrics.get_ttft().std << " ms" << std::endl;
        std::cout << "TPOT: " << metrics.get_tpot().mean << " ± " 
            << metrics.get_tpot().std << " ms/token" << std::endl;
        std::cout << "Throughput: " << metrics.get_throughput().mean << " ± " 
            << metrics.get_throughput().std << " tokens/s" << std::endl;
        std::cout << "========================================\n" << std::endl;

        // Display sample response
        std::cout << "Sample Response:" << std::endl;
        std::cout << res.texts[0] << std::endl;
    }

    return EXIT_SUCCESS;
} catch (const std::exception& error) {
 try {
    std::cerr << "Error: " << error.what() << '\n';
    } catch (const std::ios_base::failure&) {}
  return EXIT_FAILURE;
} catch (...) {
    try {
     std::cerr << "Non-exception object thrown\n";
    } catch (const std::ios_base::failure&) {}
    return EXIT_FAILURE;
}
