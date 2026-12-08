.DEFAULT_GOAL := help

ROOT := ..
RUN ?= go2_ppo_rough_terrain
UV := cd $(ROOT) && uv run
PY := $(UV) python -m
CONFIG ?= go2/configs/rough_terrain_config.yaml
MODEL ?= go2/models/$(RUN)_final.zip
VECNORMALIZE ?= go2/models/$(RUN)_vecnormalize.pkl
GAIT ?= trot
CMD ?= 0.6 0 0
FREQ ?= 2.0
GAIT_STEPS ?= 300
EVAL_EPISODES ?= 10
EVAL_STEPS ?= 3000
GRID_STEPS ?= 400
TB_PORT ?= 6006
MJX_OUT ?= go2/models/go2_mjx_params.pkl
MJX_SMOKE_OUT ?= go2/models/go2_mjx_smoke.pkl
TRAIN_ARGS ?=
EVAL_ARGS ?=
PLAY_ARGS ?=
MJX_ARGS ?=

.PHONY: help check train clean \
        evaluate evaluate-grid \
        play gait-analysis \
        train-mjx train-mjx-smoke \
        tensorboard

help:
	@echo "Go2 commands:"
	@echo "  make check                  检查环境"
	@echo "  make train                  训练 SB3 PPO"
	@echo "  make clean                  清理训练输出"
	@echo "  make evaluate               随机命令评估"
	@echo "  make evaluate-grid          固定速度网格评估"
	@echo "  make play                   播放策略"
	@echo "  make gait-analysis          分析指定步态"
	@echo "  make train-mjx              运行 MJX 训练"
	@echo "  make train-mjx-smoke        运行 MJX 冒烟测试"
	@echo "  make tensorboard            启动 TensorBoard"
	@echo ""
	@echo "Examples:"
	@echo "  make gait-analysis GAIT=pace"
	@echo "  make gait-analysis GAIT=pace CMD='0.6 0 0' FREQ=2.0"
	@echo "  make evaluate EVAL_EPISODES=20 EVAL_STEPS=1000"
	@echo "  make tensorboard TB_PORT=6007"

check:
	@echo "Checking Go2 environment"
	$(PY) go2.scripts.check_env

train:
	@echo "Starting Go2 training"
	$(PY) go2.scripts.train \
		--config $(CONFIG) \
		--run-name $(RUN) \
		$(TRAIN_ARGS)

clean:
	@echo "Cleaning Go2 training outputs"
	$(PY) go2.scripts.clear

evaluate:
	@echo "Evaluating Go2 policy with random commands"
	$(PY) go2.scripts.evaluate \
		--model $(MODEL) \
		--vec-normalize $(VECNORMALIZE) \
		--episodes $(EVAL_EPISODES) \
		--steps $(EVAL_STEPS) \
		--config $(CONFIG) \
		$(EVAL_ARGS)

evaluate-grid:
	@echo "Evaluating Go2 policy on command grid"
	$(PY) go2.scripts.evaluate \
		--model $(MODEL) \
		--vec-normalize $(VECNORMALIZE) \
		--grid \
		--steps $(GRID_STEPS) \
		--config $(CONFIG) \
		$(EVAL_ARGS)

play:
	@echo "Playing Go2 policy"
	$(PY) go2.scripts.play \
		--model $(MODEL) \
		--vec-normalize $(VECNORMALIZE) \
		--config $(CONFIG) \
		$(PLAY_ARGS)

gait-analysis:
	@echo "Analyzing gait: $(GAIT)"
	$(PY) go2.scripts.gait_analysis \
		--model $(MODEL) \
		--vec-normalize $(VECNORMALIZE) \
		--config $(CONFIG) \
		--gait $(GAIT) \
		--cmd $(CMD) \
		--frequency $(FREQ) \
		--steps $(GAIT_STEPS)

train-mjx:
	@echo "Starting Go2 MJX training"
	$(PY) go2.mjx.train_mjx \
		--config $(CONFIG) \
		--out $(MJX_OUT) \
		$(MJX_ARGS)

train-mjx-smoke:
	@echo "Starting Go2 MJX smoke test"
	$(PY) go2.mjx.train_mjx \
		--config $(CONFIG) \
		--out $(MJX_SMOKE_OUT) \
		--smoke \
		$(MJX_ARGS)

tensorboard:
	@echo "TensorBoard: http://localhost:$(TB_PORT)"
	$(UV) tensorboard \
		--logdir go2/logs/tensorboard \
		--port $(TB_PORT)