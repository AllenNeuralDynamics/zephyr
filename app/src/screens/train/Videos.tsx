// The Train path's Videos step (app/PLAN.md, "The screens"): a new clip list from a
// folder (its naming and frame, a name), or the open list's videos (add, remove, check
// files, edit as text). Its parts are in components/train-lists/.
import { ListVideos } from "@/components/train-lists/ListVideos";
import { NewList } from "@/components/train-lists/NewList";
import { useApp } from "@/store";
import { currentList, useLists } from "@/stores/lists";

export function Videos() {
  const newList = useLists((s) => s.newList);
  const listName = useLists((s) => s.listName);
  const list = useApp((s) => currentList(s.project, listName));
  if (newList || !list) return <NewList canCancel={!!list} />;
  return <ListVideos key={list.name} name={list.name} />;
}
