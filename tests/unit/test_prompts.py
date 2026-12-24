from dream_robotwin.prompts import build_action_messages, build_action_prompt


def test_build_action_prompt_uses_checkpoint_templates():
    assert build_action_prompt("pick the cup", "Be careful", "Please {instruction}.") == (
        "Please pick the cup.\n\nBe careful"
    )


def test_build_action_messages_preserves_system_and_image_slots():
    messages = build_action_messages(
        "open the drawer",
        3,
        {"system_prompt": "Control both arms.", "action_prompt": "", "task_prompt": None},
    )
    assert messages == [
        {"role": "system", "content": "Control both arms."},
        {
            "role": "user",
            "content": [
                {"type": "image"},
                {"type": "image"},
                {"type": "image"},
                {"type": "text", "text": "What action should the robot take to open the drawer?"},
            ],
        },
    ]
