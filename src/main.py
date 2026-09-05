from pathlib import Path

import yaml

from simulation.mujoco_sim import run_simulation


def main():
    project_dir = Path(__file__).resolve().parents[1]

    # 설정 읽기
    config_path = project_dir / "config" / "simulation.yaml"

    with config_path.open("r", encoding="utf-8") as file:
        sim_config = yaml.safe_load(file)

    # 프로젝트 폴더를 기준으로 월드 경로 구성
    world_path = project_dir / sim_config["world"]

    run_simulation(world_path, sim_config)


if __name__ == "__main__":
    main()