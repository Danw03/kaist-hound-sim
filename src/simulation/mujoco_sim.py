import mujoco
import mujoco.viewer


def run_simulation(world_path, config):
    # 로봇과 환경 정의
    model = mujoco.MjModel.from_xml_path(str(world_path))

    # YAML에서 읽은 물리 설정 적용
    model.opt.timestep = config["timestep"]
    model.opt.gravity[:] = config["gravity"]

    # 현재 위치·속도 등 시뮬레이션 상태
    data = mujoco.MjData(model)

    print(f"nq={model.nq}, nv={model.nv}, nu={model.nu}")
    
    # 모터가 연결된 관절과 해당 관절의 상태 배열 위치
    joint_ids = model.actuator_trnid[:, 0]
    qpos_ids = model.jnt_qposadr[joint_ids]
    qvel_ids = model.jnt_dofadr[joint_ids]

    for i in range(model.nu):
        print(
            f"{i:2d}: {model.actuator(i).name}"
            f" -> {model.joint(joint_ids[i]).name}"
            f" | qpos[{qpos_ids[i]}], qvel[{qvel_ids[i]}]"
        )

    mujoco.viewer.launch(model, data)