import unittest

import requests

from sglang.srt.utils import kill_process_tree
from sglang.test.ascend.test_ascend_utils import LLAMA_3_2_1B_INSTRUCT_WEIGHTS_PATH
from sglang.test.ci.ci_register import register_npu_ci
from sglang.test.eventually import eventually
from sglang.test.test_utils import (
    DEFAULT_TIMEOUT_FOR_SERVER_LAUNCH,
    DEFAULT_URL_FOR_TEST,
    CustomTestCase,
    popen_launch_server,
)

register_npu_ci(est_time=400, suite="extra-a-test-npu")


class TestNpuEnableResponseStore(CustomTestCase):
    """Verify the Responses API storage switch on a standalone NPU server."""

    model = LLAMA_3_2_1B_INSTRUCT_WEIGHTS_PATH
    responses_url = f"{DEFAULT_URL_FOR_TEST}/v1/responses"

    def _launch_server(self, enabled):
        other_args = [
            "--attention-backend",
            "ascend",
            "--disable-decode-cuda-graph",
            "--disable-prefill-cuda-graph",
        ]
        if enabled:
            other_args.append("--enable-response-store")

        process = popen_launch_server(
            self.model,
            DEFAULT_URL_FOR_TEST,
            timeout=DEFAULT_TIMEOUT_FOR_SERVER_LAUNCH,
            other_args=other_args,
        )
        self.addCleanup(process.wait, timeout=10)
        self.addCleanup(kill_process_tree, process.pid)

    def _create_response(self, input_text, **kwargs):
        return requests.post(
            self.responses_url,
            json={
                "model": self.model,
                "input": input_text,
                "temperature": 0,
                "max_output_tokens": 32,
                **kwargs,
            },
            timeout=60,
        )

    def _retrieve_response(self, response_id):
        return requests.get(f"{self.responses_url}/{response_id}", timeout=60)

    def _assert_generated_response(self, response):
        self.assertEqual(response.status_code, 200, response.text)
        result = response.json()
        self.assertIn(result["status"], ("completed", "incomplete"), result)
        self.assertTrue(result["id"].startswith("resp_"), result)
        self.assertTrue(result["output"], result)
        self.assertGreater(result["usage"]["output_tokens"], 0)
        return result

    def _assert_store_disabled(self, response, param):
        self.assertEqual(response.status_code, 400, response.text)
        error = response.json()["error"]
        self.assertEqual(error["param"], param)
        self.assertIn("--enable-response-store", error["message"])
        print(f"Disabled store, {param} HTTP 400: {error['message']}")

    def test_response_store_disabled_by_default(self):
        self._launch_server(enabled=False)

        first = self._assert_generated_response(
            self._create_response("The capital of France is", store=True)
        )
        self.assertIs(first["store"], True)

        self._assert_store_disabled(self._retrieve_response(first["id"]), "response_id")
        self._assert_store_disabled(
            self._create_response("Continue", previous_response_id=first["id"]),
            "previous_response_id",
        )
        self._assert_store_disabled(
            self._create_response("Say hello", background=True, store=True),
            "background",
        )

    def test_response_store_enabled(self):
        self._launch_server(enabled=True)

        first = self._assert_generated_response(
            self._create_response(
                "Remember this word: blueberry. Reply with OK.", store=True
            )
        )
        retrieved = self._assert_generated_response(
            self._retrieve_response(first["id"])
        )
        self.assertEqual(retrieved["id"], first["id"])
        self.assertEqual(retrieved["output"], first["output"])
        print(f"Retrieved response {first['id']}: {retrieved['output']}")

        follow_up = "What word did I ask you to remember?"
        standalone = self._assert_generated_response(
            self._create_response(follow_up, store=False)
        )
        chained = self._assert_generated_response(
            self._create_response(
                follow_up, previous_response_id=first["id"], store=False
            )
        )
        self.assertEqual(chained["previous_response_id"], first["id"])
        self.assertGreater(
            chained["usage"]["input_tokens"], standalone["usage"]["input_tokens"]
        )
        print(
            f"Standalone input tokens: {standalone['usage']['input_tokens']}; "
            f"chained input tokens: {chained['usage']['input_tokens']}"
        )
        self.assertEqual(self._retrieve_response(chained["id"]).status_code, 404)

        background = self._create_response("Say hello", background=True, store=True)
        self.assertEqual(background.status_code, 200, background.text)
        background_id = background.json()["id"]

        @eventually(timeout=30)
        def check_background_response():
            result = self._assert_generated_response(
                self._retrieve_response(background_id)
            )
            self.assertEqual(result["id"], background_id)
            print(f"Background response {background_id}: {result['status']}")

        check_background_response()


if __name__ == "__main__":
    unittest.main()
