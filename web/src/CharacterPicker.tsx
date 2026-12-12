import { Check, X } from "lucide-react";
import { useEffect, useRef, useState } from "react";
import { characterBustArtwork, characterVictoryArtwork } from "./art";
import { characterNames } from "./cast";
import { useI18n } from "./i18n";

export function CharacterPicker({ current, slot, onClose, onChoose }: {
  current: number;
  slot: string;
  onClose: () => void;
  onChoose: (id: number) => void;
}) {
  const { t } = useI18n();
  const dialog = useRef<HTMLDialogElement>(null);
  const [preview, setPreview] = useState(current);
  const [full, setFull] = useState(true);
  useEffect(() => {
    const element = dialog.current!;
    element.showModal();
    return () => element.close();
  }, []);

  return (
    <dialog className="character-picker" ref={dialog} aria-labelledby="cast-heading"
      onCancel={onClose} onClick={event => {
        if (event.target === dialog.current) onClose();
      }}>
      <div className="picker-layout">
        <button type="button" className="picker-close" aria-label={t("关闭")} onClick={onClose}><X /></button>
        <div className="picker-stage">
          <img alt={t(characterNames[preview])}
            src={full ? characterVictoryArtwork(preview) : characterBustArtwork(preview)} />
          <div className="picker-zoom">
            <button type="button" aria-pressed={full} onClick={() => setFull(true)}>{t("全身")}</button>
            <button type="button" aria-pressed={!full} onClick={() => setFull(false)}>{t("半身")}</button>
          </div>
        </div>
        <div className="picker-options">
          <h2 id="cast-heading">{t("选择角色")} · {slot}</h2>
          <div className="picker-grid">
            {characterNames.map((name, id) => (
              <button key={name} type="button" aria-label={t(name)} title={t(name)}
                className={`portrait-${id}`} aria-pressed={preview === id} onClick={() => setPreview(id)}>
                {preview === id && <Check size={16} aria-hidden="true" />}
              </button>
            ))}
          </div>
          <strong aria-live="polite">{t(characterNames[preview])}</strong>
          <p>{t("已入座的角色会互换位置，策略保持不变。")}</p>
          <button type="button" className="button primary" onClick={() => onChoose(preview)}>
            {t("确认选择")}
          </button>
        </div>
      </div>
    </dialog>
  );
}
