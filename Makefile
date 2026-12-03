.DEFAULT_GOAL := help

MENAGERIE_DIR := mujoco_menagerie
MENAGERIE_URL := https://github.com/google-deepmind/mujoco_menagerie.git
GO2_SCENE := $(MENAGERIE_DIR)/unitree_go2/scene.xml
GO2_MJX_SCENE := $(MENAGERIE_DIR)/unitree_go2/scene_mjx.xml

.PHONY: help setup setup-model \
        go2-check go2-train go2-clean \
        go2-evaluate go2-evaluate-grid \
        go2-play go2-gait-analysis \
        go2-train-mjx go2-train-mjx-smoke \
        go2-tensorboard

help:
	@echo "Repository commands:"
	@echo "  make setup                  安装依赖并下载 MuJoCo Menagerie"
	@echo ""
	@echo "Go2 commands:"
	@echo "  make go2-check              检查 Go2 环境"
	@echo "  make go2-train              训练 Go2"
	@echo "  make go2-clean              清理训练输出"
	@echo "  make go2-evaluate           随机命令评估"
	@echo "  make go2-evaluate-grid      固定速度网格评估"
	@echo "  make go2-play               播放训练策略"
	@echo "  make go2-gait-analysis      分析步态"
	@echo "  make go2-train-mjx          运行 MJX 训练"
	@echo "  make go2-train-mjx-smoke    运行 MJX 冒烟测试"
	@echo "  make go2-tensorboard        启动 TensorBoard"

setup: setup-model
	uv sync

setup-model:
	@if [ -f "$(GO2_SCENE)" ] && [ -f "$(GO2_MJX_SCENE)" ]; then \
		echo "MuJoCo Menagerie 已经存在"; \
	elif [ -e "$(MENAGERIE_DIR)" ]; then \
		echo "错误：$(MENAGERIE_DIR) 已存在，但缺少 Go2 模型"; \
		exit 1; \
	else \
		echo "正在下载 MuJoCo Menagerie"; \
		git clone --depth 1 "$(MENAGERIE_URL)" "$(MENAGERIE_DIR)"; \
	fi

go2-check:
	$(MAKE) -C go2 check

go2-train:
	$(MAKE) -C go2 train

go2-clean:
	$(MAKE) -C go2 clean

go2-evaluate:
	$(MAKE) -C go2 evaluate

go2-evaluate-grid:
	$(MAKE) -C go2 evaluate-grid

go2-play:
	$(MAKE) -C go2 play

go2-gait-analysis:
	$(MAKE) -C go2 gait-analysis

go2-train-mjx:
	$(MAKE) -C go2 train-mjx

go2-train-mjx-smoke:
	$(MAKE) -C go2 train-mjx-smoke

go2-tensorboard:
	$(MAKE) -C go2 tensorboard