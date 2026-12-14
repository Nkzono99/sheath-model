# AGENTS.md

## 対象と責務

- 独立したシース物理モデルと、粒子シミュレータとの結合のうちシミュレータに依存しない部分を扱う。
  結合で扱うのは、matching plane（外部モデルの境界）に外部解が課す条件、平面を外向きに通過した電子からの外部源の構築、
  外部解の反復とその状態の保存・復元に限る。
- species、メッシュ・幾何、面積、粒子重み、MPI、固定電流 closure など利用側の概念と状態は取り込まない。
  BEACH など特定の利用側の設定・出力形式も持ち込まない。
- Fortran の公開窓口は `src/sheath_model.f90`、Python は `sheath_model/`。モデルの解法は Fortran に集約し、
  `bindings/` と Python の ctypes 宣言の引数・配列・単位を揃える。共通の受け渡しは `sheath_model/_native.py` で行う。
- モデルの仮定は `docs/model/`（概要は `docs/model/index.md`）、公開 API は `docs/fortran-api.md`（Python は `docs/python-api.md`、結合は `docs/coupling.md`）、規約は `docs/conventions.md` を参照する。

## API 変更

- **互換性のためだけに旧 API、別名、未使用引数・出力、変換層を残さない。** 公開済みの API も対象とする。ユーザーが明示的に互換性を求めた場合だけ例外とする。
- 名前と実際の意味がずれた API は改名または削除し、呼び出し側・利用例・テストを同時に更新する。文書の変更内容は `working/` に記録し、公開文書は下記の公開準備時に整える。旧 API の維持だけを検証するテストも残さない。

## 物理と検証

- 代数方程式の収束と物理プロファイルの存在を区別する。数値的な根の選択を安定性の保証と呼ばない。
- 分布関数、密度、流束の整合性は独立な積分や保存則で検証する。
- 変更に応じて `fpm test` と `python -m unittest discover -s tests -v` を実行する。
  初回と Fortran の変更後は Python テストの前に `python -m pip install -e .` で共有ライブラリを作り直す。

## 作業メモと公開文書

- 調査メモ、実装メモ、計画、作業経緯、試行用スクリプト、実行ログ、中間データ・検証図は、Git 管理対象外の `working/<作業名>/` に置く。
- `working/` は `.gitignore` の `/working/` で除外する。強制追加や、公開文書からのリンクは行わない。
- 実装中の暫定仕様・文書案は `working/` に残す。README と `docs/` への逐次追記は行わない。

## 公開文書の整備

- push、公開する PR の作成、リリースなどの公開準備を依頼された時点で、公開対象として正式採用した仕様・機能を公開文書へ反映する。文書を仕上げてから、依頼された公開操作を行う。
- 変更点を末尾へ追記して済ませない。既存の文書も読み、利用者が必要とする情報と読む順序から、構成・説明・参照先を推敲し直す。既存節の書き換えや統合、重複・廃止情報の削除を含めて整理する。
- README は概要・主要な図・最小限の使い方・詳細文書への導線を中心にする。`docs/` は役割ごとに分ける: `getting-started.md`（導入と最初の計算）、`conventions.md`（単位・符号・ステータス・副作用）、`model/`（仮定・方程式・判定・適用範囲。`index.md` が概要で、`steady/`・`zhao/`・`fixed/` の下にモデル族ごとの頁を 1 主題 1 頁で置き、頁を足したら `mkdocs.yml` の nav と `model/index.md` の表に加える）、`interpretation.md`（Zhao モデルと遠方固定モデルの仮定が結果のどこに効くか、両者の関係、現実の環境への読み方。定義は `model/` に置き、ここからリンクする）、`fortran-api.md`・`python-api.md`（全項目のリファレンス）、`coupling.md`（シミュレータ結合の手順と責務）、`numerics.md`（解法と検証）、`examples.md`（図と実行例）。同じ説明を複数箇所へ増やさず、他の文書へリンクする。
- 文書中のコード例は、実行例（Fortran は `example/`、Python は `examples/`）として置くか、ビルドして動作を確かめたものにする。
- 作業メモをそのまま転記しない。候補論文一覧、未採用案、実装の進捗、試行錯誤、作業ログは公開文書へ含めない。
- 公開前に、入力・出力・単位・既定値・制約・利用例が採用した実装と一致し、参照リンクが有効であることを確認する。
- GitHub Pages のサイトは `README.md`（ホーム）と `docs/` から `mkdocs.yml` で作る。Markdown は GitHub での表示を正とし、数式・GitHub の注記・`docs/` 外へのリンクは `tools/mkdocs_hooks.py` がサイト用に変換する。文書を変えたら `python -m mkdocs build --strict` が通ることを確かめる（`main` への push で `.github/workflows/docs.yml` が `gh-pages` へ公開する）。
- 対話図は `docs/javascripts/sheath-widgets.js` が `<div class="sm-widget" data-widget="...">` に描く（GitHub では表示されない）。図の物理を変えたら、Python 実装の値と照合してから公開する。
