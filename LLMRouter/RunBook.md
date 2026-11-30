#激活虚拟环境
LLMRouter\.venv\Scripts\Activate.ps1

基线生成
Set-Location benchmark_pipeline

# 先选小规模数据集验证完整流程
python download_data.py --datasets memory_longmemeval

# 生成论文基准所需的 Qwen3 查询嵌入
python generate_embeddings.py `
  --datasets memory_longmemeval `
  --device cpu `
  --batch-size 1

# 固定基线 + 轻量学习式基线
python run_pipeline.py `
  --datasets memory_longmemeval `
  --routers largest_llm,smallest_llm,knnrouter,svmrouter,mfrouter,elorouter `
  --device cpu

python aggregate_results.py --csv