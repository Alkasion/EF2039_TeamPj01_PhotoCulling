from pathlib import Path
import numpy as np
from photocull.faces.clustering import refine_unclustered, separate_same_photo
from app import select_album, export_albums_ui


def test_second_pass_and_same_photo():
    v = np.array([[1.,0.],[1.,0.],[.60,.8],[0.,1.]])
    labels = np.array([0,0,-1,-1])
    assert refine_unclustered(v,labels,['a','b','c','d']).tolist() == [0,0,0,-1]
    assert refine_unclustered(v,labels,['a','b','a','d']).tolist() == [0,0,-1,-1]
    assert separate_same_photo(v,labels,['a','a','c','d']).tolist() == [-1,-1,-1,-1]


def test_ambiguous_face_stays_unclustered():
    v = np.array([[1.,0.],[1.,0.],[0.,1.],[0.,1.],[1.,1.]])
    assert refine_unclustered(v,np.array([0,0,1,1,-1]),list('abcde')).tolist() == [0,0,1,1,-1]


def test_albums_are_separate_and_export_preserves_original(tmp_path):
    source = tmp_path/'source'; source.mkdir()
    a = source/'a.jpg'; a.write_bytes(b'a')
    b = source/'b.jpg'; b.write_bytes(b'b')
    albums = [{'id':0,'label':'Person 01','photos':[str(a)]},{'id':1,'label':'Person 02','photos':[str(b)]}]
    assert select_album(albums,1)[0] == [(str(b),'b.jpg')]
    assert 'outside' in export_albums_ui(albums,str(source),str(source/'nested'))
    root = tmp_path/'output'
    assert 'Originals unchanged' in export_albums_ui(albums,str(source),str(root))
    assert next(root.glob('*/person_01/a.jpg')).read_bytes() == a.read_bytes()
    assert next(root.glob('*/person_02/b.jpg')).read_bytes() == b.read_bytes()


def test_album_previews_preserve_original_paths(monkeypatch, tmp_path):
    import app
    from photocull.faces import pipeline
    from photocull.types import FaceDetection, PersonCluster
    source = tmp_path / 'photos'; source.mkdir()
    paths = [source / 'a.HEIC', source / 'b.RW2']
    for path in paths:
        path.write_bytes(b'original')
    faces = [FaceDetection(path, (0, 0, 10, 10), .99, np.array([1., 0.])) for path in paths]
    monkeypatch.setattr(pipeline, 'cluster_faces', lambda _: [PersonCluster(0, faces)])
    monkeypatch.setattr(app, 'display_path', lambda path: str(path) + '.jpg')
    albums, covers, _ = app.run_people_albums(paths)
    assert albums[0]['photos'] == [str(p) for p in paths]
    assert covers[0][0] == str(paths[0]) + '.jpg'
    assert [p for p, _ in app.select_album(albums, 0)[0]] == [str(p) + '.jpg' for p in paths]
    output = tmp_path / 'out'
    app.export_albums_ui(albums, str(source), str(output))
    for path in paths:
        assert next(output.glob(f'*/person_01/{path.name}')).read_bytes() == b'original'
