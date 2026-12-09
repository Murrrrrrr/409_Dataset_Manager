
import json
from datetime import datetime
from pathlib import Path


VALID_REVIEW_STATUSES = {
    "PENDING",
    "APPROVED",
    "REJECTED",
}


class ReviewRecordError(Exception):
    """审核记录读取或保存失败。"""


class ReviewRecordService:
    """使用 JSON 文件持久化人工审核记录。"""

    def __init__(self, image_folder):

        self.image_folder = (
            Path(image_folder).expanduser().resolve()
        )

        if not self.image_folder.is_dir():
            raise ReviewRecordError(
                f"图片文件夹不存在：{self.image_folder}"
            )

        # 图片文件夹的上一级作为数据集根目录
        self.dataset_root = self.image_folder.parent

        self.metadata_folder = (
            self.dataset_root / "metadata"
        )

        self.records_path = (
            self.metadata_folder / "review_records.json"
        )

    def key_for(self, image_path):
        """获取图片相对于图片目录的路径键。"""

        image_path = (
            Path(image_path).expanduser().resolve()
        )

        try:
            relative_path = image_path.relative_to(
                self.image_folder
            )

        except ValueError as error:

            raise ReviewRecordError(
                f"图片不属于当前图片目录：{image_path}"
            ) from error

        return relative_path.as_posix()

    def load_records(self):
        """读取审核记录，不存在时返回空字典。"""

        if not self.records_path.is_file():
            return {}

        try:

            with self.records_path.open(
                "r",
                encoding="utf-8"
            ) as file:

                payload = json.load(file)

        except (
            OSError,
            UnicodeError,
            json.JSONDecodeError
        ) as error:

            raise ReviewRecordError(
                f"读取审核记录失败：{error}"
            ) from error

        if not isinstance(payload, dict):
            raise ReviewRecordError(
                "审核记录文件格式错误。"
            )

        if payload.get("version") != 1:
            raise ReviewRecordError(
                "审核记录文件版本不受支持。"
            )

        records = payload.get("records")

        if not isinstance(records, dict):
            raise ReviewRecordError(
                "审核记录中的 records 格式错误。"
            )

        normalized_records = {}

        for key, record in records.items():

            if (
                not isinstance(key, str)
                or not isinstance(record, dict)
            ):
                raise ReviewRecordError(
                    "审核记录中存在无效条目。"
                )

            status = record.get(
                "review_status",
                "PENDING"
            )

            if (
                not isinstance(status, str)
                or status not in VALID_REVIEW_STATUSES
            ):
                raise ReviewRecordError(
                    f"审核状态无效：{key}"
                )

            reviewed_at = record.get(
                "reviewed_at",
                ""
            )

            review_note = record.get(
                "review_note",
                ""
            )

            updated_at = record.get(
                "updated_at",
                ""
            )

            if not all(
                isinstance(value, str)
                for value in (
                    reviewed_at,
                    review_note,
                    updated_at
                )
            ):
                raise ReviewRecordError(
                    f"审核记录字段格式错误：{key}"
                )

            normalized_records[key] = {
                "review_status": status,
                "reviewed_at": reviewed_at,
                "review_note": review_note,
                "updated_at": updated_at,
            }

        return normalized_records

    def save_records(self, records):
        """原子写入审核记录。"""

        if not isinstance(records, dict):
            raise ReviewRecordError(
                "审核记录必须是字典。"
            )

        safe_records = {}

        for key, record in records.items():

            if (
                not isinstance(key, str)
                or not isinstance(record, dict)
            ):
                raise ReviewRecordError(
                    "审核记录中存在无效条目。"
                )

            status = record.get(
                "review_status",
                "PENDING"
            )

            if (
                not isinstance(status, str)
                or status not in VALID_REVIEW_STATUSES
            ):
                raise ReviewRecordError(
                    f"审核状态无效：{key}"
                )

            reviewed_at = record.get(
                "reviewed_at",
                ""
            )

            review_note = record.get(
                "review_note",
                ""
            )

            updated_at = record.get(
                "updated_at",
                ""
            )

            if not all(
                isinstance(value, str)
                for value in (
                    reviewed_at,
                    review_note,
                    updated_at
                )
            ):
                raise ReviewRecordError(
                    f"审核记录字段格式错误：{key}"
                )

            safe_records[key] = {
                "review_status": status,
                "reviewed_at": reviewed_at,
                "review_note": review_note,
                "updated_at": updated_at,
            }

        payload = {
            "version": 1,
            "image_folder_name": self.image_folder.name,
            "updated_at": datetime.now().astimezone().isoformat(
                timespec="seconds"
            ),
            "records": safe_records,
        }

        temporary_path = self.records_path.with_name(
            self.records_path.name + ".tmp"
        )

        try:

            self.metadata_folder.mkdir(
                parents=True,
                exist_ok=True
            )

            with temporary_path.open(
                "w",
                encoding="utf-8"
            ) as file:

                json.dump(
                    payload,
                    file,
                    ensure_ascii=False,
                    indent=4
                )

                file.write("\n")

            # 使用临时文件替换正式文件
            temporary_path.replace(
                self.records_path
            )

        except (
            OSError,
            TypeError,
            ValueError
        ) as error:

            try:

                if temporary_path.exists():
                    temporary_path.unlink()

            except OSError:
                pass

            raise ReviewRecordError(
                f"保存审核记录失败：{error}"
            ) from error
