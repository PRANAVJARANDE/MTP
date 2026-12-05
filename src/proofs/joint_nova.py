"""Single compressed proof of two independently frozen sampled-stage queues."""

from src.models.classifier_calibration import CALIBRATION_PROFILE
from src.models.vgg11_fixedpoint import PROFILE
from src.proofs.cifar_nova import CifarNovaBackend, JOINT_PROFILE, _valid_expected, _timing
from src.proofs.nova import ProofGenerationError


def joint_statement(image, calibration):
    if not _valid_expected(image) or not _valid_expected(calibration):
        raise ValueError("both server statements must contain valid queues")
    if image.get("circuit_profile") != PROFILE or calibration.get("circuit_profile") != CALIBRATION_PROFILE:
        raise ValueError("wrong image or calibration stage profile")
    if len(image["queue"]) != len(calibration["queue"]):
        raise ValueError("joint stages require equal sampled-step counts")
    if calibration["masks"] != [False] * 10 + [True]:
        raise ValueError("calibration must check fc3")
    return dict(image=image, calibration=calibration)


class JointNovaBackend(CifarNovaBackend):
    def __init__(self, executable=None):
        super().__init__(executable, profile=JOINT_PROFILE)

    def prove(self, *args, **kwargs):
        raise ValueError("use prove_joint with both stage statements and witness queues")

    def verify(self, *args, **kwargs):
        return False

    def check(self, *args, **kwargs):
        raise ValueError("use check_joint with both stage statements and witness queues")

    def prove_joint(self, expected, image_witnesses, head_witnesses):
        joint_statement(expected["image"], expected["calibration"])
        count = len(expected["image"]["queue"])
        if len(image_witnesses) != count or len(head_witnesses) != count:
            raise ValueError("both sampled-stage witness queues are required")
        response = self._call(dict(op="prove_joint", joint=expected, witnesses=image_witnesses, head_witnesses=head_witnesses))
        if "error" in response or not response.get("proof"):
            raise ProofGenerationError(str(response.get("error", "missing joint proof")))
        if response.get("steps") != count or response.get("audited_steps") != 2 * count:
            raise ProofGenerationError("wrong joint audit coverage")
        return {key: response[key] for key in ("profile", "proof", "proof_bytes", "steps", "audited_steps", "constraints", "setup_seconds", "prove_seconds")}

    def verify_joint(self, expected, proof):
        self.last_verify_seconds = 0.0
        try:
            joint_statement(expected["image"], expected["calibration"])
        except (KeyError, TypeError, ValueError):
            return False
        if not isinstance(proof, dict) or proof.get("profile") != JOINT_PROFILE or proof.get("steps") != len(expected["image"]["queue"]) or proof.get("audited_steps") != 2 * len(expected["image"]["queue"]) or not isinstance(proof.get("proof"), str):
            return False
        response = self._call(dict(op="verify_joint", joint=expected, proof=proof["proof"]))
        self.last_verify_seconds = _timing(response, "verify_seconds")
        return "error" not in response and response.get("valid") is True

    def check_joint(self, expected, image_witnesses, head_witnesses):
        joint_statement(expected["image"], expected["calibration"])
        response = self._call(dict(op="check_joint", joint=expected, witnesses=image_witnesses, head_witnesses=head_witnesses))
        if "error" in response:
            raise ProofGenerationError(str(response["error"]))
        return response
