.PHONY: check train clear evaluate evaluate-grid gait_analysis

RUN ?=go2_ppo
PY ?=uv run python -m
CONFIG ?=go2/configs/training_config.yaml
MODEL ?=go2/models/$(RUN)_final.zip
VECNORMALIZE ?= go2/models/$(RUN)_vecnormalize.pkl
GAIT ?=trot
MJX_ARGS ?=
MJX_OUT ?= go2/models/go2_mjx_params.pkl
MJX_SMOKE_OUT ?= go2/models/go2_mjx_smoke.pkl
MENAGERIE_DIR := mujoco_menagerie
MENAGERIE_URL := https://github.com/google-deepmind/mujoco_menagerie.git
GO2_SCENE := $(MENAGERIE_DIR)/unitree_go2/scene.xml
GO2_MJX_SCENE := $(MENAGERIE_DIR)/unitree_go2/scene_mjx.xml

steup: setup-model
	uv sync

setup-model:
	@if [ -f "$(GO2_SCENE)" ] && [ -f "$(GO2_MJX_SCENE)" ]; then \
		echo "MuJoCo Menagerie 已经存在"; \
	elif [ -e "$(MENAGERIE_DIR)" ]; then \
		echo "错误：$(MENAGERIE_DIR) 已存在，但缺少 Go2 模型"; \
		exit 1; \
	else \
		git clone --depth 1 "$(MENAGERIE_URL)" "$(MENAGERIE_DIR)"; \
	fi

check:
	$(PY) go2.scripts.check_env

train:
	$(PY) go2.scripts.train --config $(CONFIG)
	
clean:
	$(PY) go2.scripts.clear

evaluate:
	$(PY) go2.scripts.evaluate --model $(MODEL) --vec-normalize $(VECNORMALIZE) --episodes 10 --steps 3000

evaluate-grid:
	$(PY) go2.scripts.evaluate --model $(MODEL) --vec-normalize $(VECNORMALIZE) --grid

play:
	$(PY) go2.scripts.play --model $(MODEL) --vec-normalize $(VECNORMALIZE)

gait-analysis:
	$(PY) go2.scripts.gait_analysis \
		--model $(MODEL) \
		--vec-normalize $(VECNORMALIZE) \
		--gait $(GAIT)

train-mjx:
	$(PY) go2.mjx.train_mjx \
		--config $(CONFIG) \
		--out $(MJX_OUT) \
		$(MJX_ARGS)

train-mjx-smoke:
	$(PY) go2.mjx.train_mjx \
		--config $(CONFIG) \
		--out $(MJX_SMOKE_OUT) \
		--smoke